"""Collect 4-seat selfplay Kan opportunities and run paired shuffled-suffix counterfactual rollouts.

Uses 1 GPU inference server in the main process + N pure-CPU worker processes
(zero PyTorch imports in workers via fast_v4_numpy + SharedMemory).
"""
from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
import hashlib
import json
import multiprocessing as mp
from multiprocessing import shared_memory
from pathlib import Path
import random
import sys
import time

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
_KAN_ACTION_TYPES = ("ANKAN", "KAKAN", "DAIMINKAN")
_HU_ACTION_TYPES = ("TSUMO", "RON")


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


def _category_breakdown(arena, player_id: int) -> list[int]:
    """Return [hu, chicken, bean, cha_jiao] net score for player_id."""
    hu = chicken = bean = cha_jiao = 0
    for t in arena.round_settlement.ledger.transfers:
        if t.to_player == player_id:
            sign = 1
        elif t.from_player == player_id:
            sign = -1
        else:
            continue
        pts = sign * int(t.points)
        cname = t.category.name
        if cname == "HU":
            hu += pts
        elif cname in ("CHICKEN", "RESPONSIBILITY_CHICKEN"):
            chicken += pts
        elif cname in ("ANKAN_BEAN", "KAKAN_BEAN", "DAIMINKAN_BEAN"):
            bean += pts
        elif cname == "CHA_JIAO":
            cha_jiao += pts
    return [hu, chicken, bean, cha_jiao]


def _wall_parts(arena, gymj):
    front, back = [], []
    for e in arena.history:
        if e.action.type.name == "DRAW":
            (back if e.phase_before.name == "REPLACEMENT_DRAW" else front).append(int(e.action.tile.id))
    h = gymj.PrivilegedStateEncoder.encode(arena, arena.current_decision().player)
    middle = [int(x) for x in h.wall_tiles[:h.wall_count]]
    assert Counter(front + middle + back) == Counter({i: 4 for i in range(27)})
    return front, middle, back[::-1]


def _submit_record(arena, record, ActionEncoder):
    if arena.finished:
        raise ValueError("Recorded prefix exceeds round")
    player, action_id = int(record[0]), int(record[1])
    decision = arena.current_decision()
    if int(decision.player) != player:
        raise ValueError("Replay player mismatch")
    encoded = ActionEncoder.encode_legal_actions(decision.legal_actions)
    if not encoded.is_legal(action_id):
        raise ValueError("Replay action mismatch")
    arena.submit_action(encoded.action_at(action_id))


def _restore_prefix(ep: dict, decision_index: int, gymj):
    a = gymj.Arena(seed=ep["seed"], dealer=ep["dealer"])
    a.start_round()
    for rec in ep["actions"][:decision_index]:
        _submit_record(a, rec, gymj.ActionEncoder)
    return a


def _rebuild_with_deck(ep: dict, decision_index: int, deck: list[int], gymj):
    a = gymj.Arena.from_tiles(deck, ep["dealer"], ep["seed"])
    a.start_round()
    for rec in ep["actions"][:decision_index]:
        _submit_record(a, rec, gymj.ActionEncoder)
    return a


def _kan_eval_vec(decision_features, kan_action_id: int, kan_evaluator):
    legal_mask = tuple(1 if cand.legal else 0 for cand in decision_features.actions)
    _, evals = kan_evaluator.evaluate_best_shanten_baseline(
        decision_features.observation,
        legal_mask,
    )
    for ev in evals:
        if int(ev.action_id) == int(kan_action_id):
            return {
                "baseline_shanten": int(ev.baseline_shanten),
                "expected_shanten_after_kan": float(ev.expected_shanten_after_kan),
                "improve_probability": float(ev.improve_probability),
                "same_probability": float(ev.same_probability),
                "worse_probability": float(ev.worse_probability),
                "expected_shanten_delta": float(ev.expected_shanten_delta),
            }
    return None


def _collect_games_batch(seeds: list[int], env, eval_features):
    """Play a batch of greedy 4-seat selfplay games and extract legal non-Hu Kan roots."""
    gymj = env.gymj
    ActionEncoder = gymj.ActionEncoder
    DecisionFeatureEncoder = gymj.DecisionFeatureEncoder

    games = []
    for seed in seeds:
        dealer = seed % 4
        ar = gymj.Arena(seed=seed, dealer=dealer)
        ar.start_round()
        games.append({
            "seed": seed,
            "dealer": dealer,
            "arena": ar,
            "actions": [],
            "cases": [],
            "seen_kan": {},  # (player_id, kan_action_id) -> list of recorded shantens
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
                enc = ActionEncoder.encode_legal_actions(d.legal_actions)
                ids = list(enc.legal_action_ids)
                if len(ids) == 1:
                    choice = ids[0]
                    g["actions"].append([p, choice])
                    ar.submit_action(enc.action_at(choice))
                else:
                    feat = DecisionFeatureEncoder.encode(ar, p)
                    pending.append((g, p, enc, ids, feat))
                    next_active.append(g)
                    break

        if pending:
            all_logits = eval_features([row[4] for row in pending])
            for (g, p, enc, ids, feat), logits in zip(pending, all_logits):
                choice = int(np.argmax(logits))
                assert enc.is_legal(choice), f"illegal choice {choice}"

                # Check legal non-Hu Kan opportunities
                legal_types = {enc.action_at(aid).type.name for aid in ids}
                kan_ids = [aid for aid in ids if enc.action_at(aid).type.name in _KAN_ACTION_TYPES]
                wall_rem = int(feat.observation.wall_remaining)
                if kan_ids and not any(ht in legal_types for ht in _HU_ACTION_TYPES) and wall_rem >= 1:
                    non_kan_ids = [aid for aid in ids if enc.action_at(aid).type.name not in _KAN_ACTION_TYPES]
                    if non_kan_ids:
                        best_non_kan = max(non_kan_ids, key=lambda aid: float(logits[aid]))
                        non_kan_type = enc.action_at(best_non_kan).type.name
                        dec_idx = len(g["actions"])
                        for kid in kan_ids:
                            k_act = enc.action_at(kid)
                            k_info = _kan_eval_vec(feat, kid, env.kan_eval)
                            if k_info is None:
                                continue
                            key = (p, int(kid))
                            prev_sh = g["seen_kan"].get(key, [])
                            cur_sh = k_info["baseline_shanten"]
                            # Cap at 2 occurrences per (episode, player, kan_action_id),
                            # and only add a 2nd if baseline_shanten changed.
                            if len(prev_sh) == 0 or (len(prev_sh) == 1 and cur_sh != prev_sh[0]):
                                g["seen_kan"].setdefault(key, []).append(cur_sh)
                                g["cases"].append({
                                    "episode_seed": g["seed"],
                                    "dealer": g["dealer"],
                                    "decision_index": dec_idx,
                                    "player_id": p,
                                    "kan_action_id": int(kid),
                                    "kan_kind": k_act.type.name,
                                    "kan_tile": int(k_act.tile.id),
                                    "non_kan_action_id": int(best_non_kan),
                                    "non_kan_type": non_kan_type,
                                    "original_action_id": int(choice),
                                    "original_chose_kan": bool(choice == kid),
                                    "original_delta": float(logits[kid] - logits[best_non_kan]),
                                    "wall_remaining": wall_rem,
                                    **k_info,
                                })

                g["actions"].append([p, choice])
                g["arena"].submit_action(enc.action_at(choice))
                assert len(g["actions"]) < 1000
        active = next_active

    episodes = []
    cases = []
    for g in games:
        scores = [int(x) for x in g["arena"].round_settlement.ledger.score_deltas]
        assert sum(scores) == 0
        episodes.append({
            "seed": g["seed"],
            "dealer": g["dealer"],
            "actions": g["actions"],
            "scores": scores,
        })
        cases.extend(g["cases"])
    return episodes, cases


def _replay_kan_batch(jobs, gymj, eval_features, repeats: int):
    """Run repeats x 2 paired shuffled-suffix greedy branches (kan vs best_non_kan)."""
    ActionEncoder = gymj.ActionEncoder
    DecisionFeatureEncoder = gymj.DecisionFeatureEncoder

    root_states = []
    active = []
    for root_idx, (ep, c, path) in enumerate(jobs):
        a = _restore_prefix(ep, c["decision_index"], gymj)
        left, mid, right = _wall_parts(a, gymj)
        assert len(mid) >= 1, f"empty wall at kan root {c}"
        scores = [[None, None] for _ in range(repeats)]
        cats = [[None, None] for _ in range(repeats)]
        end_reasons = [[None, None] for _ in range(repeats)]
        root_states.append((c, Path(path), scores, cats, end_reasons))

        for k in range(repeats):
            suffix = mid.copy()
            rng_key = f"kan-cf-v1:{ep['seed']}:{c['decision_index']}:{c['kan_action_id']}:{k}"
            random.Random(rng_key).shuffle(suffix)
            deck = left + suffix + right
            for slot, start_action in enumerate((c["kan_action_id"], c["non_kan_action_id"])):
                ar = _rebuild_with_deck(ep, c["decision_index"], deck, gymj)
                if slot == 0 and k == 0:
                    assert _wall_parts(ar, gymj) == (left, suffix, right)
                active.append([root_idx, k, slot, ar, c["player_id"], start_action, 0])

    while active:
        pending = []
        next_active = []
        for item in active:
            root_idx, k, slot, ar, target_player, start_action, n = item
            while not ar.finished:
                d = ar.current_decision()
                p = int(d.player)
                enc = ActionEncoder.encode_legal_actions(d.legal_actions)
                ids = enc.legal_action_ids
                if n == 0:
                    choice = start_action
                elif len(ids) == 1:
                    choice = ids[0]
                else:
                    feat = DecisionFeatureEncoder.encode(ar, p)
                    item[6] = n
                    pending.append((item, enc, feat))
                    next_active.append(item)
                    break
                ar.submit_action(enc.action_at(choice))
                n += 1
                assert n < 1000
            else:
                deltas = [int(x) for x in ar.round_settlement.ledger.score_deltas]
                assert sum(deltas) == 0
                root_states[root_idx][2][k][slot] = deltas[target_player]
                root_states[root_idx][3][k][slot] = _category_breakdown(ar, target_player)
                root_states[root_idx][4][k][slot] = ar.result.reason.name

        if pending:
            all_logits = eval_features([row[2] for row in pending])
            for (item, enc, _), logits in zip(pending, all_logits):
                choice = int(np.argmax(logits))
                item[3].submit_action(enc.action_at(choice))
                item[6] += 1
                assert item[6] < 1000
        active = next_active

    for c, path, scores, cats, end_reasons in root_states:
        assert all(p is not None and q is not None for p, q in scores)
        cat_deltas = [
            [cats[k][0][m] - cats[k][1][m] for m in range(4)]
            for k in range(repeats)
        ]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "case": c,
            "scores": scores,
            "kan_minus_non_kan": [p - q for p, q in scores],
            "category_deltas": cat_deltas,  # [hu, chicken, bean, cha_jiao]
            "end_reasons": end_reasons,
        }), encoding="utf-8")
        tmp.replace(path)
    return len(root_states)


def _gpu_worker(worker_id, mode, runtime_dir, shm_name, specs, repeats, req_queue, resp_conn):
    scripts_str = str(_SCRIPTS_DIR)
    if scripts_str not in sys.path:
        sys.path.insert(0, scripts_str)
    import fast_v4_numpy as fvn

    env = fvn.load_runtime_no_torch(runtime_dir)
    shm = shared_memory.SharedMemory(name=shm_name)
    views = _shm_views(shm.buf, specs)

    def eval_features(feats):
        fvn.fill_v4_views(feats, views, env)
        req_queue.put(("infer", worker_id, len(feats)))
        return resp_conn.recv()

    try:
        while True:
            payload = resp_conn.recv()
            if payload is None:
                break
            if mode == "collect":
                episodes, cases = _collect_games_batch(payload, env, eval_features)
                req_queue.put(("done", worker_id, (episodes, cases)))
            else:
                done_count = _replay_kan_batch(payload, env.gymj, eval_features, repeats)
                req_queue.put(("done", worker_id, done_count))
    except BaseException:
        import traceback
        req_queue.put(("error", worker_id, traceback.format_exc()))
        raise
    finally:
        req_queue.put(("exit", worker_id, 0))
        shm.close()


def _run_gpu_pool(
    mode: str,
    runtime_dir: Path,
    model_path: Path,
    batches: list,
    workers: int,
    max_batch: int,
    repeats: int,
    on_done,
):
    import torch
    from gymj._gymj import Arena, DecisionFeatureEncoder
    from gymj.v4_agent import V4Agent
    from gymj.v4_features import V4TensorBatch, tensorize_v4_decisions

    torch.set_num_threads(2)
    agent = V4Agent.from_checkpoint(model_path, device="cuda", greedy=True)
    actor = agent.actor

    probe = Arena(seed=1, dealer=0)
    probe.start_round()
    sample_batch = tensorize_v4_decisions(
        [DecisionFeatureEncoder.encode(probe, probe.current_decision().player)]
    )
    specs, shm_size = _build_shm_layout(sample_batch, max_batch)

    ctx = mp.get_context("spawn")
    req_queue = ctx.Queue()
    batch_iter = iter(batches)
    shms, views_by_worker, send_conns, procs = [], [], [], []
    try:
        for wid in range(workers):
            shm = shared_memory.SharedMemory(create=True, size=shm_size)
            shms.append(shm)
            views_by_worker.append(_shm_views(shm.buf, specs))
            recv_conn, send_conn = ctx.Pipe(duplex=False)
            send_conns.append(send_conn)
            proc = ctx.Process(
                target=_gpu_worker,
                args=(wid, mode, str(runtime_dir), shm.name, specs, repeats, req_queue, recv_conn),
            )
            proc.start()
            recv_conn.close()
            procs.append(proc)
            send_conn.send(next(batch_iter, None))

        alive = workers
        while alive > 0:
            msg = req_queue.get()
            msgs = [msg]
            infer_count = 1 if msg[0] == "infer" else 0
            while infer_count < 6:
                try:
                    nxt = req_queue.get_nowait()
                except Exception:
                    break
                msgs.append(nxt)
                if nxt[0] == "infer":
                    infer_count += 1

            infer_reqs = []
            for kind, wid, payload in msgs:
                if kind == "infer":
                    infer_reqs.append((wid, payload))
                elif kind == "done":
                    on_done(payload)
                    send_conns[wid].send(next(batch_iter, None))
                elif kind == "exit":
                    alive -= 1
                elif kind == "error":
                    raise RuntimeError(f"worker {wid} failed:\n{payload}")

            if infer_reqs:
                with torch.inference_mode():
                    if len(infer_reqs) == 1:
                        wid, n = infer_reqs[0]
                        vw = views_by_worker[wid]
                        gpu_batch = V4TensorBatch(**{
                            name: torch.from_numpy(vw[name][:n]).to("cuda", non_blocking=True)
                            for name, _, _, _ in specs
                        })
                        logits_np = actor(gpu_batch).cpu().numpy()
                        send_conns[wid].send(logits_np)
                    else:
                        gpu_batch = V4TensorBatch(**{
                            name: torch.from_numpy(
                                np.concatenate([views_by_worker[wid][name][:n] for wid, n in infer_reqs], axis=0)
                            ).to("cuda", non_blocking=True)
                            for name, _, _, _ in specs
                        })
                        logits_np = actor(gpu_batch).cpu().numpy()
                        pos = 0
                        for wid, n in infer_reqs:
                            send_conns[wid].send(logits_np[pos:pos + n].copy())
                            pos += n

        for proc in procs:
            proc.join()
            if proc.exitcode != 0:
                raise RuntimeError(f"worker exited with code {proc.exitcode}")
    finally:
        for conn in send_conns:
            conn.close()
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        for shm in shms:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass


def _summarize(roots_dir: Path, out_dir: Path, cases: list[dict], repeats: int):
    rows = []
    for c in cases:
        p = roots_dir / f"{c['episode_seed']}_{c['decision_index']}_{c['kan_action_id']}.json"
        if p.exists():
            rows.append(json.loads(p.read_text(encoding="utf-8")))

    def group_stats(items):
        if not items:
            return {"roots": 0}
        means = [float(np.mean(r["kan_minus_non_kan"])) for r in items]
        all_d = [x for r in items for x in r["kan_minus_non_kan"]]
        cats = np.array([np.mean(r["category_deltas"], axis=0) for r in items], dtype=np.float64)
        cur_kan = sum(1 for r in items if r["case"]["original_chose_kan"])
        pos = sum(1 for m in means if m > 0.0)
        neg = sum(1 for m in means if m < 0.0)
        qg_kan = sum(
            1 for r in items for pair in r["end_reasons"] if pair[0] == "QIANG_GANG"
        )
        # Oracle gain vs current actor policy on these roots:
        # if current chose kan -> baseline is mean(kan-non_kan), else 0.
        # oracle chooses max(mean, 0).
        oracle_gain = float(np.mean([
            (max(m, 0.0) - (m if r["case"]["original_chose_kan"] else 0.0))
            for r, m in zip(items, means)
        ]))
        return {
            "roots": len(items),
            "cur_kan_rate": cur_kan / len(items),
            "mean_kan_minus_non_kan": float(np.mean(means)),
            "se_root_mean": float(np.std(means, ddof=1) / np.sqrt(len(means))) if len(means) > 1 else 0.0,
            "pos_roots": pos,
            "neg_roots": neg,
            "pos_rate": pos / len(items),
            "mean_hu_delta": float(cats[:, 0].mean()),
            "mean_chicken_delta": float(cats[:, 1].mean()),
            "mean_bean_delta": float(cats[:, 2].mean()),
            "mean_cha_jiao_delta": float(cats[:, 3].mean()),
            "qianggang_rate_kan_branch": qg_kan / (len(items) * repeats),
            "oracle_gain_per_root": oracle_gain,
            "trajectories": len(all_d),
        }

    buckets = {
        "all": rows,
        "ANKAN_all": [r for r in rows if r["case"]["kan_kind"] == "ANKAN"],
        "ANKAN_safe(worse==0)": [r for r in rows if r["case"]["kan_kind"] == "ANKAN" and r["case"]["worse_probability"] < 1e-6],
        "ANKAN_risky(worse>0)": [r for r in rows if r["case"]["kan_kind"] == "ANKAN" and r["case"]["worse_probability"] >= 1e-6],
        "ANKAN_risky_tenpai": [r for r in rows if r["case"]["kan_kind"] == "ANKAN" and r["case"]["worse_probability"] >= 1e-6 and r["case"]["baseline_shanten"] == 0],
        "ANKAN_risky_non_tenpai": [r for r in rows if r["case"]["kan_kind"] == "ANKAN" and r["case"]["worse_probability"] >= 1e-6 and r["case"]["baseline_shanten"] >= 1],
        "KAKAN_all": [r for r in rows if r["case"]["kan_kind"] == "KAKAN"],
        "KAKAN_safe(worse==0)": [r for r in rows if r["case"]["kan_kind"] == "KAKAN" and r["case"]["worse_probability"] < 1e-6],
        "KAKAN_risky(worse>0)": [r for r in rows if r["case"]["kan_kind"] == "KAKAN" and r["case"]["worse_probability"] >= 1e-6],
        "KAKAN_safe_early(wall>16)": [r for r in rows if r["case"]["kan_kind"] == "KAKAN" and r["case"]["worse_probability"] < 1e-6 and r["case"]["wall_remaining"] > 16],
        "KAKAN_safe_late(wall<=16)": [r for r in rows if r["case"]["kan_kind"] == "KAKAN" and r["case"]["worse_probability"] < 1e-6 and r["case"]["wall_remaining"] <= 16],
        "DAIMINKAN_all": [r for r in rows if r["case"]["kan_kind"] == "DAIMINKAN"],
        "DAIMINKAN_safe(worse==0)": [r for r in rows if r["case"]["kan_kind"] == "DAIMINKAN" and r["case"]["worse_probability"] < 1e-6],
        "DAIMINKAN_risky(worse>0)": [r for r in rows if r["case"]["kan_kind"] == "DAIMINKAN" and r["case"]["worse_probability"] >= 1e-6],
        "DAIMINKAN_risky_alt_PON": [r for r in rows if r["case"]["kan_kind"] == "DAIMINKAN" and r["case"]["worse_probability"] >= 1e-6 and r["case"]["non_kan_type"] == "PON"],
        "DAIMINKAN_risky_alt_PASS": [r for r in rows if r["case"]["kan_kind"] == "DAIMINKAN" and r["case"]["worse_probability"] >= 1e-6 and r["case"]["non_kan_type"] == "PASS"],
        "DAIMINKAN_safe_late(wall<=16)": [r for r in rows if r["case"]["kan_kind"] == "DAIMINKAN" and r["case"]["worse_probability"] < 1e-6 and r["case"]["wall_remaining"] <= 16],
    }

    summary = {
        "completed_roots": len(rows),
        "total_cases": len(cases),
        "repeats": repeats,
        "buckets": {k: group_stats(v) for k, v in buckets.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== KAN COUNTERFACTUAL REPLAY SUMMARY ===", flush=True)
    header = f"{'Bucket':30s} | {'N':>5s} | {'Cur%':>5s} | {'ΔScore':>7s} | {'±SE':>5s} | {'Pos%':>5s} | {'Hu':>6s} | {'Chk':>6s} | {'Bean':>6s} | {'CJ':>5s} | {'QG%':>4s} | {'Orcl':>6s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for k, st in summary["buckets"].items():
        if st["roots"] == 0:
            continue
        print(
            f"{k:30s} | {st['roots']:5d} | {100*st['cur_kan_rate']:5.1f} | "
            f"{st['mean_kan_minus_non_kan']:+7.3f} | {st['se_root_mean']:5.3f} | "
            f"{100*st['pos_rate']:5.1f} | {st['mean_hu_delta']:+6.2f} | "
            f"{st['mean_chicken_delta']:+6.2f} | {st['mean_bean_delta']:+6.2f} | "
            f"{st['mean_cha_jiao_delta']:+5.2f} | {100*st['qianggang_rate_kan_branch']:4.1f} | "
            f"{st['oracle_gain_per_root']:+6.3f}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--runtime", type=Path, default=Path(__file__).resolve().parents[2] / "python")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=6000)
    p.add_argument("--seed-start", type=int, default=2026120401)
    p.add_argument("--repeats", type=int, default=16)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--games-per-batch", type=int, default=32)
    p.add_argument("--roots-per-batch", type=int, default=2)
    args = p.parse_args()

    _bind_runtime(args.runtime)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for fast Kan counterfactual replay")

    args.out.mkdir(parents=True, exist_ok=True)
    roots_dir = args.out / "roots"
    roots_dir.mkdir(exist_ok=True)

    model_sha = _sha256_file(args.model)
    episodes_path = args.out / "episodes.jsonl"
    cases_path = args.out / "cases.jsonl"
    collect_done_path = args.out / "collect_completed.json"

    # Stage 1: Selfplay collection
    if not collect_done_path.exists():
        print(f"[Stage 1] Collecting {args.games} greedy selfplay games with {args.model.name}...", flush=True)
        t0 = time.perf_counter()
        all_seeds = list(range(args.seed_start, args.seed_start + args.games))
        seed_batches = [
            all_seeds[i:i + args.games_per_batch]
            for i in range(0, len(all_seeds), args.games_per_batch)
        ]
        episodes_all = []
        cases_all = []

        def on_collect_done(result):
            eps, cs = result
            episodes_all.extend(eps)
            cases_all.extend(cs)
            if len(episodes_all) % 512 < len(eps) or len(episodes_all) == args.games:
                dt = time.perf_counter() - t0
                print(
                    f"  collected {len(episodes_all)}/{args.games} games "
                    f"({len(episodes_all)/max(dt,1e-6):.1f} games/s, {len(cases_all)} kan roots)",
                    flush=True,
                )

        _run_gpu_pool(
            mode="collect",
            runtime_dir=args.runtime,
            model_path=args.model,
            batches=seed_batches,
            workers=args.workers,
            max_batch=args.games_per_batch,
            repeats=args.repeats,
            on_done=on_collect_done,
        )
        episodes_all.sort(key=lambda e: e["seed"])
        cases_all.sort(key=lambda c: (c["episode_seed"], c["decision_index"], c["kan_action_id"]))
        with episodes_path.open("w", encoding="utf-8") as f:
            for e in episodes_all:
                f.write(json.dumps(e) + "\n")
        with cases_path.open("w", encoding="utf-8") as f:
            for c in cases_all:
                f.write(json.dumps(c) + "\n")
        collect_done_path.write_text(json.dumps({
            "model_path": str(args.model),
            "model_sha256": model_sha,
            "runtime_dir": str(args.runtime),
            "games": len(episodes_all),
            "seed_start": args.seed_start,
            "kan_roots": len(cases_all),
            "elapsed_seconds": time.perf_counter() - t0,
        }, indent=2), encoding="utf-8")
        print(f"[Stage 1] Done in {time.perf_counter()-t0:.1f}s: {len(episodes_all)} games -> {len(cases_all)} kan roots", flush=True)
    else:
        print(f"[Stage 1] Resuming from existing {collect_done_path}", flush=True)

    # Load episodes & cases
    episodes_by_seed = {}
    with episodes_path.open("r", encoding="utf-8") as f:
        for line in f:
            ep = json.loads(line)
            episodes_by_seed[ep["seed"]] = ep
    cases = [json.loads(line) for line in cases_path.open("r", encoding="utf-8")]

    # Stage 2: Shuffled-suffix counterfactual replay
    pending_jobs = []
    for c in cases:
        out_file = roots_dir / f"{c['episode_seed']}_{c['decision_index']}_{c['kan_action_id']}.json"
        if not out_file.exists():
            pending_jobs.append((episodes_by_seed[c["episode_seed"]], c, str(out_file)))

    completed_before = len(cases) - len(pending_jobs)
    print(f"[Stage 2] Replaying {len(pending_jobs)} pending roots ({completed_before}/{len(cases)} already done, repeats={args.repeats})...", flush=True)
    if pending_jobs:
        job_batches = [
            pending_jobs[i:i + args.roots_per_batch]
            for i in range(0, len(pending_jobs), args.roots_per_batch)
        ]
        done_now = 0
        t1 = time.perf_counter()

        def on_replay_done(n_done):
            nonlocal done_now
            done_now += n_done
            tot = completed_before + done_now
            if done_now <= args.roots_per_batch or tot % 100 < args.roots_per_batch or tot == len(cases):
                dt = time.perf_counter() - t1
                rate = done_now / max(dt, 1e-6)
                eta = (len(pending_jobs) - done_now) / max(rate, 1e-6) / 60.0
                print(
                    f"  replayed {tot}/{len(cases)} roots ({rate:.2f} roots/s, ETA {eta:.1f} min)",
                    flush=True,
                )

        _run_gpu_pool(
            mode="replay",
            runtime_dir=args.runtime,
            model_path=args.model,
            batches=job_batches,
            workers=args.workers,
            max_batch=2 * args.repeats * args.roots_per_batch,
            repeats=args.repeats,
            on_done=on_replay_done,
        )
        print(f"[Stage 2] Finished {done_now} roots in {(time.perf_counter()-t1)/60.0:.2f} min", flush=True)

    _summarize(roots_dir, args.out, cases, args.repeats)


if __name__ == "__main__":
    main()
