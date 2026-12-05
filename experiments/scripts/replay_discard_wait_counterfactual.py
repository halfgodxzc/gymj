"""Screen completed 10k selfplay games for suboptimal live-wait / effective-draw discards,
then run 16x shuffled-suffix paired counterfactual rollouts (alt_max_copies vs orig_discard).

Uses 1 GPU inference server in main process + N zero-torch CPU workers via fast_v4_numpy + SharedMemory.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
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
_FIXED_CHICKENS = (16, 18)  # 8p, 1s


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


def _post_hand_metrics(post):
    routes = list(post.routes)
    sh_vec = [int(r.shanten) for r in routes]
    min_sh = min(sh_vec)
    rows = [r.effective_draws.remaining_by_tile for r in routes if int(r.shanten) == min_sh]
    eff_copies = sum(max(vals) for vals in zip(*rows)) if rows else 0
    eff_kinds = sum(1 for vals in zip(*rows) if max(vals) > 0) if rows else 0
    live_copies = int(post.live_wait_copies)
    live_kinds = int(post.live_wait_kinds)
    shape_kinds = bin(int(post.shape_wait_mask)).count("1")
    exp_hu = 0.0
    max_fan = 0
    if min_sh == 0:
        for w in post.wait_values:
            rem = int(w.remaining_copies)
            if rem > 0:
                exp_hu += float(w.base_hu_points) * rem
                if int(w.base_fan) > max_fan:
                    max_fan = int(w.base_fan)
    return {
        "sh_vec": sh_vec,
        "min_sh": min_sh,
        "eff_copies": int(eff_copies),
        "eff_kinds": int(eff_kinds),
        "live_copies": live_copies,
        "live_kinds": live_kinds,
        "shape_kinds": shape_kinds,
        "exp_hu": float(exp_hu),
        "max_fan": int(max_fan),
    }


_SCREEN_ENV = None


def _init_screen_worker(runtime_dir: str):
    global _SCREEN_ENV
    scripts_str = str(_SCRIPTS_DIR)
    if scripts_str not in sys.path:
        sys.path.insert(0, scripts_str)
    import fast_v4_numpy as fvn
    _SCREEN_ENV = fvn.load_runtime_no_torch(runtime_dir)


def _screen_episodes_chunk(episodes: list[dict]) -> list[dict]:
    gymj = _SCREEN_ENV.gymj
    ActionEncoder = gymj.ActionEncoder
    DecisionFeatureEncoder = gymj.DecisionFeatureEncoder
    ObservationEncoder = gymj.ObservationEncoder

    cases = []
    for ep in episodes:
        ar = gymj.Arena(seed=ep["seed"], dealer=ep["dealer"])
        ar.start_round()
        seen_tenpai = set()   # (player_id, orig_discard, alt_discard) -> dedup repeated turns in same hand
        seen_sh1 = set()      # (player_id, orig_discard, alt_discard)

        for idx, (p, chosen) in enumerate(ep["actions"]):
            d = ar.current_decision()
            enc = ActionEncoder.encode_legal_actions(d.legal_actions)
            assert int(d.player) == p and enc.is_legal(chosen)
            ids = enc.legal_action_ids
            # Only non-Hu discard choices with >= 2 legal discards
            if 0 <= chosen < 27 and 83 not in ids and 84 not in ids:
                legal_discards = [aid for aid in ids if 0 <= aid < 27]
                if len(legal_discards) >= 2:
                    obs = ObservationEncoder.encode(ar, p)
                    # Quick pre-filter: only shanten <= 1 (or shanten == 2 that can become 1? No, post_sh <= obs.shanten)
                    if int(obs.shanten) <= 1:
                        feat = DecisionFeatureEncoder.encode(ar, p)
                        metrics_by_d = {}
                        min_sh_all = 99
                        for did in legal_discards:
                            m = _post_hand_metrics(feat.actions[did].post_hand)
                            metrics_by_d[did] = m
                            if m["min_sh"] < min_sh_all:
                                min_sh_all = m["min_sh"]
                        orig_m = metrics_by_d[chosen]
                        wall_rem = int(obs.wall_remaining)

                        if min_sh_all == 0 and orig_m["min_sh"] == 0:
                            same_sh = [did for did in legal_discards if metrics_by_d[did]["min_sh"] == 0]
                            max_live = max(metrics_by_d[did]["live_copies"] for did in same_sh)
                            if max_live > orig_m["live_copies"]:
                                tied_best = [did for did in same_sh if metrics_by_d[did]["live_copies"] == max_live]
                                # Deterministic tie-break: higher exp_hu, avoid fixed chicken, higher live_kinds, smaller tile id
                                alt_d = max(
                                    tied_best,
                                    key=lambda did: (
                                        metrics_by_d[did]["exp_hu"],
                                        0 if did in _FIXED_CHICKENS else 1,
                                        metrics_by_d[did]["live_kinds"],
                                        -did,
                                    ),
                                )
                                dedup_key = (p, chosen, alt_d)
                                if dedup_key not in seen_tenpai:
                                    seen_tenpai.add(dedup_key)
                                    alt_m = metrics_by_d[alt_d]
                                    if orig_m["live_copies"] == 0:
                                        subtype = "tenpai_dead_to_live"
                                    elif orig_m["shape_kinds"] > alt_m["shape_kinds"]:
                                        subtype = "tenpai_trap_wider_shape"
                                    else:
                                        subtype = "tenpai_fewer_live"
                                    cases.append({
                                        "episode_seed": ep["seed"],
                                        "dealer": ep["dealer"],
                                        "decision_index": idx,
                                        "player_id": p,
                                        "group": "tenpai",
                                        "subtype": subtype,
                                        "orig_action_id": int(chosen),
                                        "alt_action_id": int(alt_d),
                                        "tied_best_ids": [int(x) for x in tied_best],
                                        "orig_live": orig_m["live_copies"],
                                        "alt_live": alt_m["live_copies"],
                                        "copy_gap": alt_m["live_copies"] - orig_m["live_copies"],
                                        "orig_shape_kinds": orig_m["shape_kinds"],
                                        "alt_shape_kinds": alt_m["shape_kinds"],
                                        "orig_live_kinds": orig_m["live_kinds"],
                                        "alt_live_kinds": alt_m["live_kinds"],
                                        "orig_max_fan": orig_m["max_fan"],
                                        "alt_max_fan": alt_m["max_fan"],
                                        "orig_exp_hu": orig_m["exp_hu"],
                                        "alt_exp_hu": alt_m["exp_hu"],
                                        "orig_is_chicken": chosen in _FIXED_CHICKENS,
                                        "alt_is_chicken": alt_d in _FIXED_CHICKENS,
                                        "same_sh_vec": orig_m["sh_vec"] == alt_m["sh_vec"],
                                        "wall_remaining": wall_rem,
                                    })
                        elif min_sh_all == 1 and orig_m["min_sh"] == 1:
                            same_sh = [did for did in legal_discards if metrics_by_d[did]["min_sh"] == 1]
                            max_eff = max(metrics_by_d[did]["eff_copies"] for did in same_sh)
                            if max_eff - orig_m["eff_copies"] >= 3:
                                tied_best = [did for did in same_sh if metrics_by_d[did]["eff_copies"] == max_eff]
                                alt_d = max(
                                    tied_best,
                                    key=lambda did: (
                                        0 if did in _FIXED_CHICKENS else 1,
                                        metrics_by_d[did]["eff_kinds"],
                                        -did,
                                    ),
                                )
                                dedup_key = (p, chosen, alt_d)
                                if dedup_key not in seen_sh1:
                                    seen_sh1.add(dedup_key)
                                    alt_m = metrics_by_d[alt_d]
                                    cases.append({
                                        "episode_seed": ep["seed"],
                                        "dealer": ep["dealer"],
                                        "decision_index": idx,
                                        "player_id": p,
                                        "group": "shanten1",
                                        "subtype": "sh1_same_vec" if orig_m["sh_vec"] == alt_m["sh_vec"] else "sh1_diff_vec",
                                        "orig_action_id": int(chosen),
                                        "alt_action_id": int(alt_d),
                                        "tied_best_ids": [int(x) for x in tied_best],
                                        "orig_live": orig_m["eff_copies"],
                                        "alt_live": alt_m["eff_copies"],
                                        "copy_gap": alt_m["eff_copies"] - orig_m["eff_copies"],
                                        "orig_shape_kinds": orig_m["eff_kinds"],
                                        "alt_shape_kinds": alt_m["eff_kinds"],
                                        "orig_live_kinds": orig_m["eff_kinds"],
                                        "alt_live_kinds": alt_m["eff_kinds"],
                                        "orig_max_fan": 0,
                                        "alt_max_fan": 0,
                                        "orig_exp_hu": 0.0,
                                        "alt_exp_hu": 0.0,
                                        "orig_is_chicken": chosen in _FIXED_CHICKENS,
                                        "alt_is_chicken": alt_d in _FIXED_CHICKENS,
                                        "same_sh_vec": orig_m["sh_vec"] == alt_m["sh_vec"],
                                        "wall_remaining": wall_rem,
                                    })
            ar.submit_action(enc.action_at(chosen))
    return cases


def _replay_batch(jobs, gymj, eval_features, repeats: int):
    ActionEncoder = gymj.ActionEncoder
    DecisionFeatureEncoder = gymj.DecisionFeatureEncoder

    root_states = []
    active = []
    for root_idx, (ep, c, path) in enumerate(jobs):
        a = _restore_prefix(ep, c["decision_index"], gymj)
        left, mid, right = _wall_parts(a, gymj)
        scores = [[None, None] for _ in range(repeats)]
        cats = [[None, None] for _ in range(repeats)]
        root_states.append((c, Path(path), scores, cats))

        for k in range(repeats):
            suffix = mid.copy()
            rng_key = f"disc-cf-v1:{ep['seed']}:{c['decision_index']}:{c['alt_action_id']}:{k}"
            random.Random(rng_key).shuffle(suffix)
            deck = left + suffix + right
            # slot 0 = alt (max copies), slot 1 = orig (current actor)
            for slot, start_action in enumerate((c["alt_action_id"], c["orig_action_id"])):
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

        if pending:
            all_logits = eval_features([row[2] for row in pending])
            for (item, enc, _), logits in zip(pending, all_logits):
                choice = int(np.argmax(logits))
                item[3].submit_action(enc.action_at(choice))
                item[6] += 1
                assert item[6] < 1000
        active = next_active

    for c, path, scores, cats in root_states:
        assert all(p is not None and q is not None for p, q in scores)
        cat_deltas = [
            [cats[k][0][m] - cats[k][1][m] for m in range(4)]
            for k in range(repeats)
        ]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "case": c,
            "scores": scores,
            "alt_minus_orig": [p - q for p, q in scores],
            "category_deltas": cat_deltas,
        }), encoding="utf-8")
        tmp.replace(path)
    return len(root_states)


def _gpu_worker(worker_id, runtime_dir, shm_name, specs, repeats, req_queue, resp_conn):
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
            done_count = _replay_batch(payload, env.gymj, eval_features, repeats)
            req_queue.put(("done", worker_id, done_count))
    except BaseException:
        import traceback
        req_queue.put(("error", worker_id, traceback.format_exc()))
        raise
    finally:
        req_queue.put(("exit", worker_id, 0))
        shm.close()


def _run_gpu_replay(runtime_dir: Path, model_path: Path, batches: list, workers: int, max_batch: int, repeats: int, on_done):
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
                args=(wid, str(runtime_dir), shm.name, specs, repeats, req_queue, recv_conn),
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
        p = roots_dir / f"{c['episode_seed']}_{c['decision_index']}_{c['alt_action_id']}.json"
        if p.exists():
            rows.append(json.loads(p.read_text(encoding="utf-8")))

    def stats(items):
        if not items:
            return {"roots": 0}
        means = [float(np.mean(r["alt_minus_orig"])) for r in items]
        cats = np.array([np.mean(r["category_deltas"], axis=0) for r in items], dtype=np.float64)
        se = float(np.std(means, ddof=1) / np.sqrt(len(means))) if len(means) > 1 else 0.0
        pos = sum(1 for m in means if m > 0.0)
        return {
            "roots": len(items),
            "mean_alt_minus_orig": float(np.mean(means)),
            "se": se,
            "pos_rate": pos / len(items),
            "mean_hu": float(cats[:, 0].mean()),
            "mean_chk": float(cats[:, 1].mean()),
            "mean_bean": float(cats[:, 2].mean()),
            "mean_cj": float(cats[:, 3].mean()),
            "oracle_gain": float(np.mean([max(m, 0.0) for m in means])),
        }

    t_rows = [r for r in rows if r["case"]["group"] == "tenpai"]
    s1_rows = [r for r in rows if r["case"]["group"] == "shanten1"]

    buckets = {
        "ALL": rows,
        "tenpai_all": t_rows,
        "tenpai_dead_to_live (0->live)": [r for r in t_rows if r["case"]["subtype"] == "tenpai_dead_to_live"],
        "tenpai_trap_wider_shape": [r for r in t_rows if r["case"]["subtype"] == "tenpai_trap_wider_shape"],
        "tenpai_fewer_live": [r for r in t_rows if r["case"]["subtype"] == "tenpai_fewer_live"],
        "tenpai_same_fan (alt>=orig)": [r for r in t_rows if r["case"]["alt_max_fan"] >= r["case"]["orig_max_fan"]],
        "tenpai_lose_fan (alt<orig)": [r for r in t_rows if r["case"]["alt_max_fan"] < r["case"]["orig_max_fan"]],
        "tenpai_no_chicken_discard": [r for r in t_rows if not r["case"]["alt_is_chicken"]],
        "tenpai_alt_discards_chicken": [r for r in t_rows if r["case"]["alt_is_chicken"]],
        "tenpai_gap==1": [r for r in t_rows if r["case"]["copy_gap"] == 1],
        "tenpai_gap==2": [r for r in t_rows if r["case"]["copy_gap"] == 2],
        "tenpai_gap>=3": [r for r in t_rows if r["case"]["copy_gap"] >= 3],
        "shanten1_all (gap>=3)": s1_rows,
        "sh1_same_vec_no_chicken": [r for r in s1_rows if r["case"]["same_sh_vec"] and not r["case"]["alt_is_chicken"]],
        "sh1_diff_vec_no_chicken": [r for r in s1_rows if (not r["case"]["same_sh_vec"]) and not r["case"]["alt_is_chicken"]],
        "sh1_alt_discards_chicken": [r for r in s1_rows if r["case"]["alt_is_chicken"]],
        "sh1_gap_3_to_5": [r for r in s1_rows if 3 <= r["case"]["copy_gap"] <= 5],
        "sh1_gap>=6": [r for r in s1_rows if r["case"]["copy_gap"] >= 6],
    }

    summary = {
        "completed_roots": len(rows),
        "total_cases": len(cases),
        "repeats": repeats,
        "buckets": {k: stats(v) for k, v in buckets.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== DISCARD LIVE-WAIT / EFFECTIVE-DRAW COUNTERFACTUAL SUMMARY ===", flush=True)
    header = f"{'Bucket':32s} | {'N':>5s} | {'ΔScore':>7s} | {'±SE':>5s} | {'Pos%':>5s} | {'Hu':>6s} | {'Chk':>6s} | {'Bean':>5s} | {'CJ':>5s} | {'Orcl':>6s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for k, st in summary["buckets"].items():
        if st["roots"] == 0:
            continue
        print(
            f"{k:32s} | {st['roots']:5d} | {st['mean_alt_minus_orig']:+7.3f} | {st['se']:5.3f} | "
            f"{100*st['pos_rate']:5.1f} | {st['mean_hu']:+6.2f} | {st['mean_chk']:+6.2f} | "
            f"{st['mean_bean']:+5.2f} | {st['mean_cj']:+5.2f} | {st['oracle_gain']:+6.3f}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--runtime", type=Path, default=Path(__file__).resolve().parents[2] / "python")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=16)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--roots-per-batch", type=int, default=2)
    p.add_argument("--max-sh1-roots", type=int, default=3000)
    p.add_argument("--screen-only", action="store_true")
    args = p.parse_args()

    _bind_runtime(args.runtime)
    args.out.mkdir(parents=True, exist_ok=True)
    roots_dir = args.out / "roots"
    roots_dir.mkdir(exist_ok=True)

    episodes_by_seed = {}
    episodes_list = []
    with args.episodes.open("r", encoding="utf-8") as f:
        for line in f:
            ep = json.loads(line)
            episodes_by_seed[ep["seed"]] = ep
            episodes_list.append(ep)
    print(f"Loaded {len(episodes_list)} episodes from {args.episodes}", flush=True)

    cases_path = args.out / "cases.jsonl"
    if not cases_path.exists():
        t0 = time.perf_counter()
        chunk_size = max(1, (len(episodes_list) + args.workers * 4 - 1) // (args.workers * 4))
        chunks = [episodes_list[i:i + chunk_size] for i in range(0, len(episodes_list), chunk_size)]
        all_cases = []
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_screen_worker,
            initargs=(str(args.runtime),),
        ) as ex:
            for chunk_cases in ex.map(_screen_episodes_chunk, chunks):
                all_cases.extend(chunk_cases)

        tenpai_cases = [c for c in all_cases if c["group"] == "tenpai"]
        sh1_cases = [c for c in all_cases if c["group"] == "shanten1"]
        print(
            f"[Screen] Done in {time.perf_counter()-t0:.1f}s: "
            f"tenpai={len(tenpai_cases)} ("
            f"dead={sum(1 for c in tenpai_cases if c['subtype']=='tenpai_dead_to_live')}, "
            f"trap={sum(1 for c in tenpai_cases if c['subtype']=='tenpai_trap_wider_shape')}, "
            f"other={sum(1 for c in tenpai_cases if c['subtype']=='tenpai_fewer_live')}), "
            f"shanten1(gap>=3)={len(sh1_cases)}",
            flush=True,
        )

        # Keep ALL tenpai cases, and deterministically sample up to max_sh1_roots shanten1 cases
        sh1_cases.sort(key=lambda c: (c["episode_seed"], c["decision_index"], c["alt_action_id"]))
        if args.max_sh1_roots > 0 and len(sh1_cases) > args.max_sh1_roots:
            rng = random.Random(20261204)
            sh1_cases = rng.sample(sh1_cases, args.max_sh1_roots)
        selected = sorted(
            tenpai_cases + sh1_cases,
            key=lambda c: (c["episode_seed"], c["decision_index"], c["alt_action_id"]),
        )
        with cases_path.open("w", encoding="utf-8") as f:
            for c in selected:
                f.write(json.dumps(c) + "\n")
        print(f"[Screen] Saved {len(selected)} selected roots to {cases_path} (all {len(tenpai_cases)} tenpai + {len(sh1_cases)} shanten1)", flush=True)
    else:
        print(f"[Screen] Resuming from existing {cases_path}", flush=True)

    cases = [json.loads(line) for line in cases_path.open("r", encoding="utf-8")]
    if args.screen_only:
        return

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for fast replay")

    pending_jobs = []
    for c in cases:
        out_file = roots_dir / f"{c['episode_seed']}_{c['decision_index']}_{c['alt_action_id']}.json"
        if not out_file.exists():
            pending_jobs.append((episodes_by_seed[c["episode_seed"]], c, str(out_file)))

    completed_before = len(cases) - len(pending_jobs)
    print(f"[Replay] Running {len(pending_jobs)} pending roots ({completed_before}/{len(cases)} done, repeats={args.repeats})...", flush=True)
    if pending_jobs:
        job_batches = [
            pending_jobs[i:i + args.roots_per_batch]
            for i in range(0, len(pending_jobs), args.roots_per_batch)
        ]
        done_now = 0
        t1 = time.perf_counter()

        def on_done(n_done):
            nonlocal done_now
            done_now += n_done
            tot = completed_before + done_now
            if done_now <= args.roots_per_batch or tot % 200 < args.roots_per_batch or tot == len(cases):
                dt = time.perf_counter() - t1
                rate = done_now / max(dt, 1e-6)
                eta = (len(pending_jobs) - done_now) / max(rate, 1e-6) / 60.0
                print(f"  replayed {tot}/{len(cases)} roots ({rate:.2f} roots/s, ETA {eta:.1f} min)", flush=True)

        _run_gpu_replay(
            runtime_dir=args.runtime,
            model_path=args.model,
            batches=job_batches,
            workers=args.workers,
            max_batch=2 * args.repeats * args.roots_per_batch,
            repeats=args.repeats,
            on_done=on_done,
        )
        print(f"[Replay] Finished {done_now} roots in {(time.perf_counter()-t1)/60.0:.2f} min", flush=True)

    _summarize(roots_dir, args.out, cases, args.repeats)


if __name__ == "__main__":
    main()
