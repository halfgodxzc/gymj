"""Fast 5,000-game selfplay audit of current champion F0164A05 covering:
1. Discard effective-draw misses across sh = 0, 1, 2, 3+ (isolating pure misses vs big-hand/chicken trade-offs)
2. Pon decision profile (by shanten delta, instant tenpai, eff gain, fixed chicken 1s/8p, meld count, late wall)

Uses 1 GPU inference server + 8 pure-CPU workers via fast_v4_numpy + SharedMemory (~85s for 5,000 games).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import dataclasses
import hashlib
import json
import multiprocessing as mp
from multiprocessing import shared_memory
from pathlib import Path
import sys
import time

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
_FIXED_CHICKENS = (16, 18)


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
    return h.hexdigest()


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


def _hand_sh_eff_big(hand):
    routes = list(hand.routes)
    min_sh = min(int(r.shanten) for r in routes)
    rows = [r.effective_draws.remaining_by_tile for r in routes if int(r.shanten) == min_sh]
    eff = int(sum(max(vals) for vals in zip(*rows))) if rows else 0
    # Big route progress: min shanten across 7-pairs (1), all-triplets (2), and 3 flushes
    big_sh = min(
        int(routes[1].shanten),
        int(routes[2].shanten),
        *(int(fl.shanten) for fl in hand.flushes),
    )
    lw = int(hand.live_wait_copies) if min_sh == 0 else 0
    return min_sh, eff, lw, big_sh


def _audit_games_batch(seeds: list[int], env, eval_features):
    gymj = env.gymj
    ActionEncoder = gymj.ActionEncoder
    DecisionFeatureEncoder = gymj.DecisionFeatureEncoder

    games = []
    for seed in seeds:
        dealer = seed % 4
        ar = gymj.Arena(seed=seed, dealer=dealer)
        ar.start_round()
        games.append({"seed": seed, "arena": ar})

    disc_stats = defaultdict(lambda: Counter())
    pon_stats = defaultdict(lambda: [0, 0])  # [opps, pons]

    active = list(games)
    while active:
        pending = []
        next_active = []
        for g in active:
            ar = g["arena"]
            while not ar.finished:
                d = ar.current_decision()
                p = int(d.player)
                enc = ActionEncoder.encode_legal_actions(d.legal_actions)
                ids = list(enc.legal_action_ids)
                if len(ids) == 1:
                    ar.submit_action(enc.action_at(ids[0]))
                else:
                    feat = DecisionFeatureEncoder.encode(ar, p)
                    pending.append((g, p, enc, ids, feat))
                    next_active.append(g)
                    break

        if pending:
            all_logits = eval_features([row[4] for row in pending])
            for (g, p, enc, ids, feat), logits in zip(pending, all_logits):
                choice = int(np.argmax(logits))

                # 1) Discard efficiency audit (no Hu, >=2 legal discards, chose a discard)
                if 0 <= choice < 27 and 83 not in ids and 84 not in ids:
                    legal_d = [aid for aid in ids if 0 <= aid < 27]
                    if len(legal_d) >= 2:
                        info = {t: _hand_sh_eff_big(feat.actions[t].post_hand) for t in legal_d}
                        min_sh = min(v[0] for v in info.values())
                        sh_key = f"sh={min_sh}" if min_sh <= 3 else "sh>=4"
                        st = disc_stats[sh_key]
                        st["total"] += 1

                        c_sh, c_eff, c_lw, c_big = info[choice]
                        if c_sh > min_sh:
                            st["worsen_sh"] += 1
                            if c_big < min(v[3] for t, v in info.items() if v[0] == min_sh):
                                st["worsen_sh_for_big"] += 1
                        else:
                            min_sh_tiles = [(t, v) for t, v in info.items() if v[0] == min_sh]
                            metric_idx = 2 if min_sh == 0 else 1  # live_wait for sh=0, eff_copies for sh>=1
                            best_val = max(v[metric_idx] for _, v in min_sh_tiles)
                            chosen_val = info[choice][metric_idx]
                            gap = best_val - chosen_val
                            st["same_sh_total"] += 1
                            if gap == 0:
                                st["hit_max"] += 1
                            else:
                                st["miss_any"] += 1
                                st["sum_gap"] += gap
                                # Check if ALL max-eff tiles are either fixed chickens or worse on big-hand route
                                best_tiles = [(t, v) for t, v in min_sh_tiles if v[metric_idx] == best_val]
                                has_non_chicken_same_big = any(
                                    (t not in _FIXED_CHICKENS) and (v[3] <= c_big)
                                    for t, v in best_tiles
                                )
                                pure = has_non_chicken_same_big
                                if gap >= 3:
                                    st["miss_gap>=3"] += 1
                                    if pure:
                                        st["pure_miss_gap>=3"] += 1
                                        st["pure_sum_gap>=3"] += gap
                                if gap >= 4:
                                    st["miss_gap>=4"] += 1
                                    if pure:
                                        st["pure_miss_gap>=4"] += 1
                                        st["pure_sum_gap>=4"] += gap
                                if gap >= 6:
                                    st["miss_gap>=6"] += 1
                                    if pure:
                                        st["pure_miss_gap>=6"] += 1
                                        st["pure_sum_gap>=6"] += gap
                                if gap >= 8:
                                    st["miss_gap>=8"] += 1
                                    if pure:
                                        st["pure_miss_gap>=8"] += 1
                                if pure:
                                    st["pure_miss_any"] += 1
                                    st["pure_sum_gap"] += gap
                                else:
                                    # Distinguish chicken vs big-hand reason
                                    if all(t in _FIXED_CHICKENS for t, _ in best_tiles):
                                        st["miss_keep_chicken"] += 1
                                    else:
                                        st["miss_keep_big"] += 1

                # 2) Pon audit (Pon=81 legal, Pass=85 legal, no Hu legal)
                if 81 in ids and 85 in ids and 83 not in ids and 84 not in ids and feat.pon_follow_up.available:
                    pon_tile = int(feat.actions[81].semantics.tile)
                    did_pon = 1 if choice == 81 else 0
                    b_sh, b_eff, b_lw, b_big = _hand_sh_eff_big(feat.public_state.hand)
                    post_list = [
                        _hand_sh_eff_big(hand)
                        for hand, legal in zip(feat.pon_follow_up.post_discard_hands, feat.pon_follow_up.discard_mask)
                        if legal
                    ]
                    if post_list:
                        a_sh = min(x[0] for x in post_list)
                        best_after = [x for x in post_list if x[0] == a_sh]
                        a_eff = max(x[1] for x in best_after)
                        a_big = min(x[3] for x in best_after)
                        wall = int(feat.observation.wall_remaining)
                        sp = feat.public_state.players[0]
                        self_melds = int(sp.meld_count)
                        self_liab = int(sp.fixed_chicken_count) + int(sp.chongfeng_chicken_count) + sum(int(x) for x in sp.bean_type_counts)
                        is_fc = pon_tile in _FIXED_CHICKENS

                        def add_p(k):
                            pon_stats[k][0] += 1
                            pon_stats[k][1] += did_pon

                        add_p("ALL_PON_OPPS")
                        if is_fc:
                            add_p("TILE_FIXED_CHICKEN(1s/8p)")
                            if a_sh < b_sh:
                                add_p("TILE_FIXED_CHICKEN|SH_IMPROVE")
                            elif a_sh == b_sh:
                                add_p("TILE_FIXED_CHICKEN|SH_SAME")
                            else:
                                add_p("TILE_FIXED_CHICKEN|SH_WORSE")
                        if a_sh < b_sh:
                            add_p("SH_IMPROVE_ALL")
                            add_p(f"SH_IMPROVE_{b_sh}->{a_sh}")
                            if b_sh == 1 and a_sh == 0 and wall <= 24:
                                add_p("SH_1->0_LATE(WALL<=24)")
                                if self_liab > 0:
                                    add_p("SH_1->0_LATE_LIAB>=1")
                        elif a_sh == b_sh:
                            add_p("SH_SAME_ALL")
                            add_p(f"SH_SAME_sh={b_sh}")
                            de = a_eff - b_eff
                            if de >= 4:
                                add_p("SH_SAME|EFF_GAIN>=+4")
                            elif de >= 1:
                                add_p("SH_SAME|EFF_GAIN_+1..+3")
                            elif de == 0:
                                add_p("SH_SAME|EFF_GAIN==0")
                            elif de >= -3:
                                add_p("SH_SAME|EFF_LOSS_-1..-3")
                            else:
                                add_p("SH_SAME|EFF_LOSS<=-4")
                            if a_big < b_big:
                                add_p("SH_SAME|BIG_ROUTE_IMPROVE")
                        else:
                            add_p("SH_WORSE_ALL")
                        if self_melds >= 2:
                            add_p("SELF_MELDS>=2")
                        elif self_melds == 1:
                            add_p("SELF_MELDS==1")
                        else:
                            add_p("SELF_MELDS==0")

                g["arena"].submit_action(enc.action_at(choice))

        active = next_active

    return {
        "n_games": len(games),
        "disc_stats": {k: dict(v) for k, v in disc_stats.items()},
        "pon_stats": {k: list(v) for k, v in pon_stats.items()},
    }


def _gpu_worker(worker_id, runtime_dir, shm_name, specs, req_queue, resp_conn):
    scripts_str = str(_SCRIPTS_DIR)
    if scripts_str not in sys.path:
        sys.path.insert(0, scripts_str)
    import fast_v4_numpy as fvn

    env = fvn.load_runtime_no_torch(runtime_dir)
    shm = shared_memory.SharedMemory(name=shm_name)
    views = _shm_views(shm.buf, specs)

    def eval_features(feats):
        n = len(feats)
        max_b = next(iter(views.values())).shape[0]
        if n <= max_b:
            fvn.fill_v4_views(feats, views, env)
            req_queue.put(("infer", worker_id, n))
            return resp_conn.recv()
        out = None
        pos = 0
        while pos < n:
            chunk = feats[pos : pos + max_b]
            k = len(chunk)
            fvn.fill_v4_views(chunk, views, env)
            req_queue.put(("infer", worker_id, k))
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
            res = _audit_games_batch(payload, env, eval_features)
            req_queue.put(("done", worker_id, res))
    except BaseException:
        import traceback
        req_queue.put(("error", worker_id, traceback.format_exc()))
        raise
    finally:
        req_queue.put(("exit", worker_id, 0))
        shm.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", default=str(Path(__file__).resolve().parents[2] / "python"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--games", type=int, default=5000)
    parser.add_argument("--seed-base", type=int, default=66000000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-games", type=int, default=125)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _bind_runtime(args.runtime)

    import torch
    from gymj._gymj import Arena, DecisionFeatureEncoder
    from gymj.v4_agent import V4Agent
    from gymj.v4_features import V4TensorBatch, tensorize_v4_decisions

    t0 = time.perf_counter()
    model_path = Path(args.model)
    model_sha = _sha256_file(model_path)
    agent = V4Agent.from_checkpoint(str(model_path), device="cuda", greedy=True)
    actor = agent.actor.eval()
    print(f"Auditing {model_path.name} ({model_sha[:12]}) across {args.games} games ...", flush=True)

    probe = Arena(seed=1, dealer=0)
    probe.start_round()
    sample_batch = tensorize_v4_decisions([DecisionFeatureEncoder.encode(probe, int(probe.current_decision().player))])
    max_batch = max(args.batch_games * 2, 256)
    specs, shm_size = _build_shm_layout(sample_batch, max_batch)

    all_seeds = [args.seed_base + i for i in range(args.games)]
    batches = [all_seeds[i : i + args.batch_games] for i in range(0, len(all_seeds), args.batch_games)]
    batch_iter = iter(batches)

    ctx = mp.get_context("spawn")
    req_queue = ctx.Queue()
    shms, views_by_worker, send_conns, procs = [], [], [], []
    agg_disc = defaultdict(lambda: Counter())
    agg_pon = defaultdict(lambda: [0, 0])
    done_games = [0]

    def on_done(res):
        done_games[0] += res["n_games"]
        for k, v in res["disc_stats"].items():
            agg_disc[k].update(v)
        for k, v in res["pon_stats"].items():
            agg_pon[k][0] += v[0]
            agg_pon[k][1] += v[1]
        if done_games[0] % 1000 == 0 or done_games[0] == args.games:
            dt = time.perf_counter() - t0
            print(f"  audited {done_games[0]}/{args.games} games ({done_games[0]/dt:.1f} g/s)", flush=True)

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
                pending = [(wid, payload)]
                while len(pending) < args.workers:
                    try:
                        m2 = req_queue.get_nowait()
                    except Exception:
                        break
                    if m2[0] == "infer":
                        pending.append((m2[1], m2[2]))
                    elif m2[0] == "done":
                        on_done(m2[2])
                        send_conns[m2[1]].send(next(batch_iter, None))
                    elif m2[0] == "exit":
                        alive -= 1
                    elif m2[0] == "error":
                        raise RuntimeError(f"worker {m2[1]} failed:\n{m2[2]}")

                if len(pending) == 1:
                    w0, n0 = pending[0]
                    vw = views_by_worker[w0]
                    tbatch = V4TensorBatch(**{
                        name: torch.from_numpy(vw[name][:n0]).to("cuda", non_blocking=True)
                        for name, _, _, _ in specs
                    })
                    with torch.inference_mode():
                        logits = actor(tbatch).cpu().numpy()
                    send_conns[w0].send(logits)
                else:
                    tbatch = V4TensorBatch(**{
                        name: torch.from_numpy(
                            np.concatenate([views_by_worker[w][name][:n] for w, n in pending], axis=0)
                        ).to("cuda", non_blocking=True)
                        for name, _, _, _ in specs
                    })
                    with torch.inference_mode():
                        logits = actor(tbatch).cpu().numpy()
                    off = 0
                    for w, n in pending:
                        send_conns[w].send(logits[off : off + n])
                        off += n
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
    n_seats = args.games * 4

    lines = [
        "# 5,000-Game Discard (sh=0/1/2/3+) & Pon Diagnostic Audit",
        "",
        f"- Model: `{model_path}` (`{model_sha[:12]}`)",
        f"- Games: `{args.games}` (`{n_seats}` seat-rounds) in `{elapsed:.1f}s` (`{args.games/elapsed:.1f} g/s`)",
        "",
        "## 1. Discard Effective-Draw Misses by Shanten (`min_sh`)",
        "",
        "| Shanten | Total Discards | Opps/Seat | WorsenSh% | HitMax% (SameSh) | MissAny% | PureMissAny% | PureMiss gap>=3 (Opps/Seat, AvgGap) | PureMiss gap>=4 (Opps/Seat, AvgGap) | PureMiss gap>=6 (Opps/Seat) | PureMiss gap>=8 | KeepChicken% / KeepBig% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sk in ("sh=0", "sh=1", "sh=2", "sh=3", "sh>=4"):
        st = agg_disc.get(sk)
        if not st or st["total"] == 0:
            continue
        tot = st["total"]
        ss = max(st["same_sh_total"], 1)
        p3 = st["pure_miss_gap>=3"]
        p4 = st["pure_miss_gap>=4"]
        p6 = st["pure_miss_gap>=6"]
        p8 = st["pure_miss_gap>=8"]
        lines.append(
            f"| `{sk}` | {tot:,} | {tot/n_seats:.2f} | {100*st['worsen_sh']/tot:.1f}% | "
            f"{100*st['hit_max']/ss:.1f}% | {100*st['miss_any']/ss:.1f}% | {100*st['pure_miss_any']/ss:.1f}% | "
            f"{p3:,} ({p3/n_seats:.2f}/s, {st['pure_sum_gap>=3']/max(p3,1):.1f}) | "
            f"{p4:,} ({p4/n_seats:.2f}/s, {st['pure_sum_gap>=4']/max(p4,1):.1f}) | "
            f"{p6:,} ({p6/n_seats:.2f}/s) | {p8:,} ({p8/n_seats:.2f}/s) | "
            f"{100*st['miss_keep_chicken']/ss:.1f}% / {100*st['miss_keep_big']/ss:.1f}% |"
        )

    lines += [
        "",
        "## 2. Pon Decision Profile on Current Champion (`F0164A05`)",
        "",
        "| Pon Bucket | Opps | Opps/Seat | Pon Count | Pon% |",
        "|---|---:|---:|---:|---:|",
    ]
    pon_order = [
        "ALL_PON_OPPS",
        "SH_IMPROVE_ALL",
        "SH_IMPROVE_1->0",
        "SH_1->0_LATE(WALL<=24)",
        "SH_1->0_LATE_LIAB>=1",
        "SH_IMPROVE_2->1",
        "SH_IMPROVE_3->2",
        "SH_IMPROVE_4->3",
        "SH_SAME_ALL",
        "SH_SAME_sh=0",
        "SH_SAME_sh=1",
        "SH_SAME_sh=2",
        "SH_SAME_sh=3",
        "SH_SAME|EFF_GAIN>=+4",
        "SH_SAME|EFF_GAIN_+1..+3",
        "SH_SAME|EFF_GAIN==0",
        "SH_SAME|EFF_LOSS_-1..-3",
        "SH_SAME|EFF_LOSS<=-4",
        "SH_SAME|BIG_ROUTE_IMPROVE",
        "SH_WORSE_ALL",
        "TILE_FIXED_CHICKEN(1s/8p)",
        "TILE_FIXED_CHICKEN|SH_IMPROVE",
        "TILE_FIXED_CHICKEN|SH_SAME",
        "TILE_FIXED_CHICKEN|SH_WORSE",
        "SELF_MELDS==0",
        "SELF_MELDS==1",
        "SELF_MELDS>=2",
    ]
    for pk in pon_order:
        if pk not in agg_pon:
            continue
        opps, pons = agg_pon[pk]
        lines.append(f"| `{pk}` | {opps:,} | {opps/n_seats:.3f} | {pons:,} | {100*pons/max(opps,1):.1f}% |")

    md = "\n".join(lines) + "\n"
    (out_dir / "audit.md").write_text(md, encoding="utf-8")
    (out_dir / "audit.json").write_text(
        json.dumps({"disc": {k: dict(v) for k, v in agg_disc.items()}, "pon": dict(agg_pon)}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved report to {out_dir / 'audit.md'}\n", flush=True)
    print(md, flush=True)


if __name__ == "__main__":
    main()
