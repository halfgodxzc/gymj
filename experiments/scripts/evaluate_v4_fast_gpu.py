"""20x faster GPU-batched fixed-wall evaluator for V4 matchups (default 10,000 games).

100% protocol-compatible with gymj.evaluate_v4_matchups:
  - 6 balanced seat-pair rotations per unique wall: (0,1), (2,3), (0,2), (1,3), (0,3), (1,2)
  - dealer = wall_index % 4, seed = seed_start + wall_index
  - deterministic argmax inference for both candidate and baseline V4 models
  - wall-cluster 95% bootstrap CI (10,000 resamples) + wall-cluster SE, z-score, one-sided p-value

Uses 1 main GPU inference server (hosting both candidate and baseline actors on CUDA)
+ N pure-CPU SharedMemory workers (zero torch in workers) via fast_v4_numpy (~70-100 games/s).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import dataclasses
import hashlib
import json
import math
import multiprocessing as mp
from multiprocessing import shared_memory
from pathlib import Path
import sys
import time

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
SEAT_PAIR_ORDER = (
    (0, 1),
    (2, 3),
    (0, 2),
    (1, 3),
    (0, 3),
    (1, 2),
)
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 932_000_999


def _bind_runtime(runtime_dir: Path | str) -> None:
    runtime_str = str(Path(runtime_dir).resolve())
    scripts_str = str(_SCRIPTS_DIR)
    if scripts_str not in sys.path:
        sys.path.insert(0, scripts_str)
    if runtime_str not in sys.path:
        sys.path.insert(0, runtime_str)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _build_shm_layout(sample_batch, max_batch: int):
    specs = []
    offset = 0
    for fl in dataclasses.fields(sample_batch):
        tensor = getattr(sample_batch, fl.name)
        if tensor is None:
            continue
        arr = tensor.numpy()
        dtype = arr.dtype
        offset = (offset + 7) & ~7
        shape = (max_batch,) + arr.shape[1:]
        nbytes = int(np.prod(shape)) * dtype.itemsize
        specs.append((fl.name, offset, shape, dtype.str))
        offset += nbytes
    return specs, max(offset, 8)


def _shm_views(buf, specs):
    return {
        name: np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=buf, offset=offset)
        for name, offset, shape, dtype_str in specs
    }


def _build_schedule(games: int, seed_start: int) -> list[tuple[int, int, int, int, tuple[int, int]]]:
    """Return list of (game_index, wall_index, seed, dealer, candidate_seats)."""
    pair_count = len(SEAT_PAIR_ORDER)
    return [
        (
            gi,
            gi // pair_count,
            seed_start + (gi // pair_count),
            (gi // pair_count) % 4,
            SEAT_PAIR_ORDER[gi % pair_count],
        )
        for gi in range(games)
    ]


def _run_eval_batch(cases, env, eval_dual_features):
    gymj = env.gymj
    ActionEncoder = gymj.ActionEncoder
    DecisionFeatureEncoder = gymj.DecisionFeatureEncoder

    games = []
    for gi, wi, seed, dealer, cand_seats in cases:
        ar = gymj.Arena(seed=seed, dealer=dealer)
        ar.start_round()
        games.append({
            "gi": gi,
            "wi": wi,
            "seed": seed,
            "dealer": dealer,
            "cand_seats": set(cand_seats),
            "arena": ar,
            "actions": [Counter(), Counter()],  # 0=cand, 1=base
            "steps": 0,
        })

    active = list(games)
    while active:
        pending = []
        next_active = []
        for g in active:
            ar = g["arena"]
            while not ar.finished:
                d = ar.current_decision()
                p = int(d.player)
                side = 0 if p in g["cand_seats"] else 1
                enc = ActionEncoder.encode_legal_actions(d.legal_actions)
                ids = list(enc.legal_action_ids)
                if len(ids) == 1:
                    choice = ids[0]
                    act = enc.action_at(choice)
                    g["actions"][side][act.type.name] += 1
                    ar.submit_action(act)
                    g["steps"] += 1
                    assert g["steps"] < 1000
                else:
                    feat = DecisionFeatureEncoder.encode(ar, p)
                    pending.append((g, side, enc, feat))
                    next_active.append(g)
                    break

        if pending:
            feats = [row[3] for row in pending]
            sides = np.array([row[1] for row in pending], dtype=np.uint8)
            all_logits = eval_dual_features(feats, sides)
            for (g, side, enc, _), logits in zip(pending, all_logits):
                choice = int(np.argmax(logits))
                act = enc.action_at(choice)
                g["actions"][side][act.type.name] += 1
                g["arena"].submit_action(act)
                g["steps"] += 1
                assert g["steps"] < 1000

        active = next_active

    # Collect compact per-game results
    results = []
    for g in games:
        ar = g["arena"]
        res = ar.result
        sett = ar.round_settlement
        deltas = [int(x) for x in sett.ledger.score_deltas]
        cand_seats = g["cand_seats"]

        cand_score_sum = sum(deltas[p] for p in cand_seats)
        # Per-side stats: [hu, big_hu, fp]
        side_hu = [0, 0]
        side_big = [0, 0]
        side_fp = [0, 0]
        for hs in sett.hu_settlements:
            s = 0 if int(hs.player_id) in cand_seats else 1
            side_hu[s] += 1
            if int(hs.score.total_fan) > 1:
                side_big[s] += 1
        if int(res.fangpao_player) < 4:
            s = 0 if int(res.fangpao_player) in cand_seats else 1
            side_fp[s] += 1

        # Score components for candidate side (sum of 2 candidate seats): [hu, chicken, resp, bean, cha_jiao]
        comp = [0, 0, 0, 0, 0]
        for t in sett.ledger.transfers:
            to_c = int(t.to_player) in cand_seats
            fr_c = int(t.from_player) in cand_seats
            if to_c == fr_c:
                continue
            pts = int(t.points) if to_c else -int(t.points)
            cn = t.category.name
            if cn == "HU":
                comp[0] += pts
            elif cn == "CHICKEN":
                comp[1] += pts
            elif cn == "RESPONSIBILITY_CHICKEN":
                comp[2] += pts
            elif cn in ("ANKAN_BEAN", "KAKAN_BEAN", "DAIMINKAN_BEAN"):
                comp[3] += pts
            elif cn == "CHA_JIAO":
                comp[4] += pts

        results.append({
            "wi": g["wi"],
            "reason": res.reason.name,
            "cand_score_sum": cand_score_sum,
            "side_hu": side_hu,
            "side_big": side_big,
            "side_fp": side_fp,
            "comp": comp,
            "actions": [dict(g["actions"][0]), dict(g["actions"][1])],
        })
    return results


def _gpu_worker(worker_id, runtime_dir, shm_name, specs, req_queue, resp_conn):
    scripts_str = str(_SCRIPTS_DIR)
    if scripts_str not in sys.path:
        sys.path.insert(0, scripts_str)
    import fast_v4_numpy as fvn

    env = fvn.load_runtime_no_torch(runtime_dir)
    shm = shared_memory.SharedMemory(name=shm_name)
    views = _shm_views(shm.buf, specs)
    max_b = next(iter(views.values())).shape[0]

    def eval_dual_features(feats, sides):
        n = len(feats)
        if n <= max_b:
            fvn.fill_v4_views(feats, views, env)
            req_queue.put(("infer", worker_id, (n, sides.tobytes())))
            return resp_conn.recv()
        out = None
        pos = 0
        while pos < n:
            chunk = feats[pos : pos + max_b]
            sc = sides[pos : pos + max_b]
            k = len(chunk)
            fvn.fill_v4_views(chunk, views, env)
            req_queue.put(("infer", worker_id, (k, sc.tobytes())))
            lc = resp_conn.recv()
            if out is None:
                out = np.empty((n, lc.shape[1]), dtype=np.float32)
            out[pos : pos + k] = lc
            pos += k
        return out

    try:
        while True:
            payload = resp_conn.recv()
            if payload is None:
                break
            res = _run_eval_batch(payload, env, eval_dual_features)
            req_queue.put(("done", worker_id, res))
    except BaseException:
        import traceback
        req_queue.put(("error", worker_id, traceback.format_exc()))
        raise
    finally:
        req_queue.put(("exit", worker_id, 0))
        shm.close()


def _wall_cluster_stats(results: list[dict]):
    by_wall = defaultdict(list)
    for r in results:
        by_wall[r["wi"]].append(r["cand_score_sum"])
    wall_ids = sorted(by_wall.keys())
    wall_sums = np.array([sum(by_wall[w]) for w in wall_ids], dtype=np.float64)
    wall_seats = np.array([2.0 * len(by_wall[w]) for w in wall_ids], dtype=np.float64)

    total_seats = float(wall_seats.sum())
    mean = float(wall_sums.sum() / total_seats)

    # Wall-cluster bootstrap 95% CI (exact match to evaluate_v4_matchups.py)
    n_walls = len(wall_ids)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, n_walls, size=(BOOTSTRAP_RESAMPLES, n_walls))
    boot_means = wall_sums[idx].sum(axis=1) / wall_seats[idx].sum(axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))
    se = float(boot_means.std(ddof=1))
    z = mean / se if se > 1e-12 else 0.0
    # One-sided normal p-value for H1: mean > 0
    p_one_sided = 0.5 * math.erfc(z / math.sqrt(2.0))
    return mean, (ci_lo, ci_hi), se, z, p_one_sided, n_walls


def main():
    parser = argparse.ArgumentParser(description="20x faster GPU-batched fixed-wall V4 evaluator.")
    parser.add_argument("--runtime", default=str(Path(__file__).resolve().parents[2] / "python"))
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline-v4", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--games", type=int, default=10000)
    parser.add_argument("--seed-start", type=int, default=932000001)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-games", type=int, default=120)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _bind_runtime(args.runtime)

    import torch
    from gymj._gymj import Arena, DecisionFeatureEncoder
    from gymj.v4_agent import V4Agent
    from gymj.v4_features import V4TensorBatch, tensorize_v4_decisions

    t0 = time.perf_counter()
    cand_path = Path(args.candidate)
    base_path = Path(args.baseline_v4)
    cand_sha = _sha256_file(cand_path)
    base_sha = _sha256_file(base_path)

    torch.set_num_threads(2)
    actor_cand = V4Agent.from_checkpoint(str(cand_path), device="cuda", greedy=True).actor.eval()
    actor_base = (
        actor_cand
        if cand_sha == base_sha
        else V4Agent.from_checkpoint(str(base_path), device="cuda", greedy=True).actor.eval()
    )
    print(f"Candidate: {cand_path.name} ({cand_sha[:12]})", flush=True)
    print(f"Baseline : {base_path.name} ({base_sha[:12]})", flush=True)
    print(f"Games    : {args.games} (seed_start={args.seed_start}, unique_walls={(args.games + 5)//6})", flush=True)

    probe = Arena(seed=1, dealer=0)
    probe.start_round()
    sample_batch = tensorize_v4_decisions([DecisionFeatureEncoder.encode(probe, int(probe.current_decision().player))])
    max_batch = max(args.batch_games * 2, 256)
    specs, shm_size = _build_shm_layout(sample_batch, max_batch)

    schedule = _build_schedule(args.games, args.seed_start)
    batches = [schedule[i : i + args.batch_games] for i in range(0, len(schedule), args.batch_games)]
    batch_iter = iter(batches)

    ctx = mp.get_context("spawn")
    req_queue = ctx.Queue()
    shms, views_by_worker, send_conns, procs = [], [], [], []
    all_results = []

    def on_done(res_list):
        all_results.extend(res_list)
        n_done = len(all_results)
        if n_done % 1200 < len(res_list) or n_done == args.games:
            dt = max(time.perf_counter() - t0, 1e-6)
            cur_mean = sum(r["cand_score_sum"] for r in all_results) / (2.0 * n_done)
            print(f"  completed {n_done}/{args.games} games ({n_done/dt:.1f} g/s, running mean={cur_mean:+.4f})", flush=True)

    def run_dual_gpu(pending_list):
        # pending_list: [(wid, n, sides_np), ...]
        if len(pending_list) == 1:
            w0, n0, s0 = pending_list[0]
            vw = views_by_worker[w0]
            cpu_arrays = {name: vw[name][:n0] for name, _, _, _ in specs}
            sides_all = s0
        else:
            cpu_arrays = {
                name: np.concatenate([views_by_worker[w][name][:n] for w, n, _ in pending_list], axis=0)
                for name, _, _, _ in specs
            }
            sides_all = np.concatenate([s for _, _, s in pending_list], axis=0)

        tot = len(sides_all)
        out_logits = np.empty((tot, 87), dtype=np.float32)

        idx0 = np.where(sides_all == 0)[0]
        idx1 = np.where(sides_all == 1)[0]

        with torch.inference_mode():
            if len(idx0) > 0:
                if len(idx0) == tot:
                    tb0 = V4TensorBatch(**{k: torch.from_numpy(v).to("cuda", non_blocking=True) for k, v in cpu_arrays.items()})
                else:
                    tb0 = V4TensorBatch(**{k: torch.from_numpy(v[idx0]).to("cuda", non_blocking=True) for k, v in cpu_arrays.items()})
                out_logits[idx0] = actor_cand(tb0).cpu().numpy()
            if len(idx1) > 0:
                if len(idx1) == tot:
                    tb1 = V4TensorBatch(**{k: torch.from_numpy(v).to("cuda", non_blocking=True) for k, v in cpu_arrays.items()})
                else:
                    tb1 = V4TensorBatch(**{k: torch.from_numpy(v[idx1]).to("cuda", non_blocking=True) for k, v in cpu_arrays.items()})
                out_logits[idx1] = actor_base(tb1).cpu().numpy()

        off = 0
        for w, n, _ in pending_list:
            send_conns[w].send(out_logits[off : off + n])
            off += n

    try:
        for wid in range(args.workers):
            shm = shared_memory.SharedMemory(create=True, size=shm_size)
            shms.append(shm)
            views_by_worker.append(_shm_views(shm.buf, specs))
            recv_conn, send_conn = ctx.Pipe(duplex=False)
            send_conns.append(send_conn)
            proc = ctx.Process(target=_gpu_worker, args=(wid, str(args.runtime), shm.name, specs, req_queue, recv_conn))
            proc.start()
            recv_conn.close()
            procs.append(proc)
            send_conn.send(next(batch_iter, None))

        alive = args.workers
        while alive > 0:
            kind, wid, payload = req_queue.get()
            if kind == "infer":
                n0, sb0 = payload
                pending = [(wid, n0, np.frombuffer(sb0, dtype=np.uint8))]
                while len(pending) < args.workers:
                    try:
                        m2 = req_queue.get_nowait()
                    except Exception:
                        break
                    if m2[0] == "infer":
                        nk, sbk = m2[2]
                        pending.append((m2[1], nk, np.frombuffer(sbk, dtype=np.uint8)))
                    elif m2[0] == "done":
                        on_done(m2[2])
                        send_conns[m2[1]].send(next(batch_iter, None))
                    elif m2[0] == "exit":
                        alive -= 1
                    elif m2[0] == "error":
                        raise RuntimeError(f"worker {m2[1]} failed:\n{m2[2]}")
                run_dual_gpu(pending)
            elif kind == "done":
                on_done(payload)
                send_conns[wid].send(next(batch_iter, None))
            elif kind == "exit":
                alive -= 1
            elif kind == "error":
                raise RuntimeError(f"worker {wid} failed:\n{payload}")
    finally:
        for sc in send_conns:
            try:
                sc.close()
            except Exception:
                pass
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        for shm in shms:
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass

    elapsed = time.perf_counter() - t0
    mean, (ci_lo, ci_hi), se, z, p_val, n_walls = _wall_cluster_stats(all_results)
    seat_rounds = 2 * len(all_results)

    pos_r = sum(1 for r in all_results if r["cand_score_sum"] > 0)
    neg_r = sum(1 for r in all_results if r["cand_score_sum"] < 0)
    tie_r = len(all_results) - pos_r - neg_r
    reasons = Counter(r["reason"] for r in all_results)
    comp_tot = [sum(r["comp"][m] for r in all_results) for m in range(5)]  # hu, chkn, resp, bean, cj

    sides_out = []
    for s in (0, 1):
        hu = sum(r["side_hu"][s] for r in all_results)
        big = sum(r["side_big"][s] for r in all_results)
        fp = sum(r["side_fp"][s] for r in all_results)
        ac = Counter()
        for r in all_results:
            ac.update(r["actions"][s])
        sides_out.append({
            "seat_rounds": seat_rounds,
            "hu_count": hu,
            "hu_rate": hu / seat_rounds,
            "big_hand_count": big,
            "big_hand_rate_among_hu": big / max(hu, 1),
            "fangpao_count": fp,
            "fangpao_rate": fp / seat_rounds,
            "pon_per_seat": ac.get("PON", 0) / seat_rounds,
            "kan_per_seat": (ac.get("ANKAN", 0) + ac.get("KAKAN", 0) + ac.get("DAIMINKAN", 0)) / seat_rounds,
            "ready_per_seat": ac.get("DECLARE_READY", 0) / seat_rounds,
        })

    report = {
        "candidate": {"path": str(cand_path), "sha256": cand_sha},
        "baseline_v4": {"path": str(base_path), "sha256": base_sha},
        "games": len(all_results),
        "unique_walls": n_walls,
        "seed_start": args.seed_start,
        "elapsed_seconds": elapsed,
        "games_per_second": len(all_results) / elapsed,
        "candidate_mean_score_per_seat": mean,
        "candidate_score_95ci": [ci_lo, ci_hi],
        "wall_cluster_se": se,
        "z_score": z,
        "p_one_sided": p_val,
        "rounds_win_lose_tie": [pos_r, neg_r, tie_r],
        "end_reasons": dict(reasons),
        "candidate_component_totals": {
            "hu": comp_tot[0],
            "chicken": comp_tot[1],
            "resp_chicken": comp_tot[2],
            "bean": comp_tot[3],
            "cha_jiao": comp_tot[4],
        },
        "sides": {"candidate": sides_out[0], "baseline": sides_out[1]},
    }
    (out_dir / "matchup.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    c0, b0 = sides_out[0], sides_out[1]
    md = "\n".join([
        "# V4 固定牌墙 GPU 批量正式评估",
        "",
        f"- 候选模型：`{cand_path}` (`{cand_sha[:12]}`)",
        f"- 基线模型：`{base_path}` (`{base_sha[:12]}`)",
        f"- 局数：`{len(all_results):,}`（独立牌墙 `{n_walls:,}`，起点种子 `{args.seed_start}`，每方 `{seat_rounds:,}` 席局）",
        f"- 耗时：`{elapsed:.1f}s`（**`{len(all_results)/elapsed:.1f} 局/秒`**）",
        "",
        "## 核心结论",
        "",
        f"- **每席净分**：**`{mean:+.4f}`**（95% 置信区间 **`[{ci_lo:+.4f}, {ci_hi:+.4f}]`**，墙聚类 SE = `{se:.4f}`）",
        f"- **统计显著性**：**`z = {z:+.2f}`**（单侧 $p = {p_val:.4g}$）",
        f"- **局胜负平**：`{pos_r:,}` 胜 / `{neg_r:,}` 负 / `{tie_r:,}` 平",
        f"- **候选方净得分拆解**：胡 `{comp_tot[0]:+d}` / 鸡 `{comp_tot[1]:+d}` / 责任鸡 `{comp_tot[2]:+d}` / 豆 `{comp_tot[3]:+d}` / 查叫 `{comp_tot[4]:+d}`",
        "",
        "| 指标 | 候选模型 | 基线模型 | 差值 |",
        "|---|---:|---:|---:|",
        f"| 胡牌率（次） | {100*c0['hu_rate']:.2f}% ({c0['hu_count']:,}) | {100*b0['hu_rate']:.2f}% ({b0['hu_count']:,}) | {100*(c0['hu_rate']-b0['hu_rate']):+.2f}% ({c0['hu_count']-b0['hu_count']:+d}) |",
        f"| 放炮率（次） | {100*c0['fangpao_rate']:.2f}% ({c0['fangpao_count']:,}) | {100*b0['fangpao_rate']:.2f}% ({b0['fangpao_count']:,}) | {100*(c0['fangpao_rate']-b0['fangpao_rate']):+.2f}% ({c0['fangpao_count']-b0['fangpao_count']:+d}) |",
        f"| 大牌占比（次） | {100*c0['big_hand_rate_among_hu']:.2f}% ({c0['big_hand_count']:,}) | {100*b0['big_hand_rate_among_hu']:.2f}% ({b0['big_hand_count']:,}) | {100*(c0['big_hand_rate_among_hu']-b0['big_hand_rate_among_hu']):+.2f}% |",
        f"| 每席碰 / 杠 / 报听 | {c0['pon_per_seat']:.4f} / {c0['kan_per_seat']:.4f} / {c0['ready_per_seat']:.4f} | {b0['pon_per_seat']:.4f} / {b0['kan_per_seat']:.4f} / {b0['ready_per_seat']:.4f} | — |",
        "",
    ])
    (out_dir / "matchup.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
