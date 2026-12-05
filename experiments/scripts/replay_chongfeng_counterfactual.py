"""Collect 10,000 4-seat selfplay games of the current champion model, screen Chongfeng chicken
(1s / 8p) discard opportunities, and run 16x shuffled-suffix counterfactual rollouts
comparing [rush Chongfeng chicken] vs [best non-Chongfeng discard].

Uses 1 GPU inference server in main process + N pure-CPU workers (zero torch in workers)
via fast_v4_numpy + SharedMemory.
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
_FIXED_CHICKENS = (16, 18)  # 8p=16, 1s=18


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
    """Return [hu, chicken, resp_chicken, bean, cha_jiao] net score for player_id."""
    hu = chicken = resp = bean = cha_jiao = 0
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
        elif cname == "CHICKEN":
            chicken += pts
        elif cname == "RESPONSIBILITY_CHICKEN":
            resp += pts
        elif cname in ("ANKAN_BEAN", "KAKAN_BEAN", "DAIMINKAN_BEAN"):
            bean += pts
        elif cname == "CHA_JIAO":
            cha_jiao += pts
    return [hu, chicken, resp, bean, cha_jiao]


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


def _post_sh_eff(post):
    routes = list(post.routes)
    min_sh = min(int(r.shanten) for r in routes)
    rows = [r.effective_draws.remaining_by_tile for r in routes if int(r.shanten) == min_sh]
    eff_copies = sum(max(vals) for vals in zip(*rows)) if rows else 0
    return min_sh, int(eff_copies)


def _collect_games_batch(seeds: list[int], env, eval_features):
    """Play greedy 4-seat selfplay games and extract Chongfeng chicken discard opportunities."""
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
            "seen_fixed": {16: False, 18: False},
            "player_discarded": [0, 0, 0, 0],
            "recorded_opp": {},  # (player_id, tile_id) -> {"kept": bool, "rushed": bool}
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
                    if 0 <= choice < 27:
                        g["player_discarded"][p] += 1
                        if choice in _FIXED_CHICKENS:
                            g["seen_fixed"][choice] = True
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
                assert enc.is_legal(choice)

                # Check Chongfeng-eligible discard opportunities (no Hu, >= 2 legal discards, actor chose a discard)
                if 0 <= choice < 27 and 83 not in ids and 84 not in ids:
                    legal_d = [aid for aid in ids if 0 <= aid < 27]
                    if len(legal_d) >= 2:
                        is_opening = (g["player_discarded"][p] == 0)
                        eligible_cf = [
                            t for t in _FIXED_CHICKENS
                            if t in legal_d and ((not g["seen_fixed"][t]) or is_opening)
                        ]
                        non_cf_d = [aid for aid in legal_d if aid not in eligible_cf]
                        if eligible_cf and non_cf_d:
                            best_non_cf = max(non_cf_d, key=lambda aid: float(logits[aid]))
                            dec_idx = len(g["actions"])
                            wall_rem = int(feat.observation.wall_remaining)
                            hand_counts = feat.observation.hand_counts
                            for t in eligible_cf:
                                orig_rushed = (choice == t)
                                # If actor rushed the *other* chicken, keep_action is best_non_cf;
                                # if actor kept t by picking a non-cf discard, keep_action is choice.
                                keep_id = best_non_cf if choice in eligible_cf else choice
                                rec_state = g["recorded_opp"].setdefault((p, t), {"kept": False, "rushed": False})
                                should_record = (orig_rushed and not rec_state["rushed"]) or (
                                    (not orig_rushed) and not rec_state["kept"]
                                )
                                if should_record:
                                    if orig_rushed:
                                        rec_state["rushed"] = True
                                    else:
                                        rec_state["kept"] = True
                                    cf_sh, cf_eff = _post_sh_eff(feat.actions[t].post_hand)
                                    kp_sh, kp_eff = _post_sh_eff(feat.actions[keep_id].post_hand)
                                    # Also check min shanten across all legal discards
                                    min_sh_all = min(
                                        min(int(r.shanten) for r in feat.actions[d_id].post_hand.routes)
                                        for d_id in legal_d
                                    )
                                    mode = "global_first" if not g["seen_fixed"][t] else "opening_follow"
                                    g["cases"].append({
                                        "episode_seed": g["seed"],
                                        "dealer": g["dealer"],
                                        "decision_index": dec_idx,
                                        "player_id": p,
                                        "chicken_tile": int(t),
                                        "chicken_name": "1s" if t == 18 else "8p",
                                        "chongfeng_mode": mode,
                                        "chongfeng_action_id": int(t),
                                        "keep_action_id": int(keep_id),
                                        "orig_action_id": int(choice),
                                        "orig_rushed": bool(orig_rushed),
                                        "orig_logit_margin": float(logits[t] - logits[keep_id]),
                                        "chicken_copies": int(hand_counts[t]),
                                        "min_shanten": int(min_sh_all),
                                        "cf_shanten": int(cf_sh),
                                        "keep_shanten": int(kp_sh),
                                        "shanten_cost": int(cf_sh - kp_sh),
                                        "cf_eff": int(cf_eff),
                                        "keep_eff": int(kp_eff),
                                        "eff_diff": int(cf_eff - kp_eff),
                                        "player_discard_turn": int(g["player_discarded"][p]),
                                        "wall_remaining": wall_rem,
                                    })

                if 0 <= choice < 27:
                    g["player_discarded"][p] += 1
                    if choice in _FIXED_CHICKENS:
                        g["seen_fixed"][choice] = True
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


def _replay_chongfeng_batch(jobs, gymj, eval_features, repeats: int):
    """Run repeats x 2 paired shuffled-suffix branches: slot 0 = rush chicken, slot 1 = keep chicken."""
    ActionEncoder = gymj.ActionEncoder
    DecisionFeatureEncoder = gymj.DecisionFeatureEncoder

    root_states = []
    active = []
    for root_idx, (ep, c, path) in enumerate(jobs):
        a = _restore_prefix(ep, c["decision_index"], gymj)
        left, mid, right = _wall_parts(a, gymj)
        scores = [[None, None] for _ in range(repeats)]
        cats = [[None, None] for _ in range(repeats)]
        jiao_flags = [[None, None] for _ in range(repeats)]
        resp_triggered = [False for _ in range(repeats)]
        root_states.append((c, Path(path), scores, cats, jiao_flags, resp_triggered))

        for k in range(repeats):
            suffix = mid.copy()
            rng_key = f"cf-v1:{ep['seed']}:{c['decision_index']}:{c['chicken_tile']}:{k}"
            random.Random(rng_key).shuffle(suffix)
            deck = left + suffix + right
            # slot 0 = rush chongfeng chicken, slot 1 = keep (best non-chongfeng discard)
            for slot, start_action in enumerate((c["chongfeng_action_id"], c["keep_action_id"])):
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
                cat = _category_breakdown(ar, target_player)
                root_states[root_idx][3][k][slot] = cat
                ch = ar.round_settlement.chicken
                is_j = bool(ch.players[target_player].is_jiao) if ch is not None else False
                root_states[root_idx][4][k][slot] = is_j
                if slot == 0 and ch is not None:
                    c_tile = root_states[root_idx][0]["chicken_tile"]
                    for rc in ch.responsibility_chickens:
                        if int(rc.source_player) == target_player and int(rc.tile.id) == c_tile:
                            root_states[root_idx][5][k] = True
                            break

        if pending:
            all_logits = eval_features([row[2] for row in pending])
            for (item, enc, _), logits in zip(pending, all_logits):
                choice = int(np.argmax(logits))
                item[3].submit_action(enc.action_at(choice))
                item[6] += 1
                assert item[6] < 1000
        active = next_active

    for c, path, scores, cats, jiao_flags, resp_triggered in root_states:
        assert all(p is not None and q is not None for p, q in scores)
        cat_deltas = [
            [cats[k][0][m] - cats[k][1][m] for m in range(5)]
            for k in range(repeats)
        ]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "case": c,
            "scores": scores,
            "rush_minus_keep": [p - q for p, q in scores],
            "category_deltas": cat_deltas,  # [hu, chicken, resp_chicken, bean, cha_jiao]
            "jiao_flags": jiao_flags,
            "resp_triggered": resp_triggered,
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
                done_count = _replay_chongfeng_batch(payload, env.gymj, eval_features, repeats)
                req_queue.put(("done", worker_id, done_count))
    except BaseException:
        import traceback
        req_queue.put(("error", worker_id, traceback.format_exc()))
        raise
    finally:
        req_queue.put(("exit", worker_id, 0))
        shm.close()


def _run_gpu_pool(mode, runtime_dir, model_path, batches, workers, max_batch, repeats, on_done):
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
        p = roots_dir / f"{c['episode_seed']}_{c['decision_index']}_{c['chicken_tile']}.json"
        if p.exists():
            rows.append(json.loads(p.read_text(encoding="utf-8")))

    def stats(items):
        if not items:
            return {"roots": 0}
        means = [float(np.mean(r["rush_minus_keep"])) for r in items]
        cats = np.array([np.mean(r["category_deltas"], axis=0) for r in items], dtype=np.float64)
        se = float(np.std(means, ddof=1) / np.sqrt(len(means))) if len(means) > 1 else 0.0
        cur_rush = sum(1 for r in items if r["case"]["orig_rushed"]) / len(items)
        pos = sum(1 for m in means if m > 0.0) / len(items)
        resp_rate = float(np.mean([np.mean(r["resp_triggered"]) for r in items]))
        jiao_rush = float(np.mean([np.mean([jf[0] for jf in r["jiao_flags"]]) for r in items]))
        jiao_keep = float(np.mean([np.mean([jf[1] for jf in r["jiao_flags"]]) for r in items]))
        # Flip gain if switching ALL roots in this bucket to the better fixed side:
        # Actually report current policy baseline EV vs rush vs keep + oracle
        oracle_gain = float(np.mean([
            max(m, 0.0) - (m if r["case"]["orig_rushed"] else 0.0)
            for r, m in zip(items, means)
        ]))
        return {
            "roots": len(items),
            "cur_rush_rate": cur_rush,
            "mean_rush_minus_keep": float(np.mean(means)),
            "se": se,
            "pos_rate": pos,
            "hu": float(cats[:, 0].mean()),
            "chk": float(cats[:, 1].mean()),
            "resp": float(cats[:, 2].mean()),
            "bean": float(cats[:, 3].mean()),
            "cj": float(cats[:, 4].mean()),
            "resp_call_rate": resp_rate,
            "jiao_rush": jiao_rush,
            "jiao_keep": jiao_keep,
            "oracle_gain": oracle_gain,
        }

    rushed = [r for r in rows if r["case"]["orig_rushed"]]
    kept = [r for r in rows if not r["case"]["orig_rushed"]]

    buckets = {
        "ALL": rows,
        "MODEL_RUSHED (all)": rushed,
        "  rushed_1s": [r for r in rushed if r["case"]["chicken_tile"] == 18],
        "  rushed_8p": [r for r in rushed if r["case"]["chicken_tile"] == 16],
        "  rushed_sh_cost==0": [r for r in rushed if r["case"]["shanten_cost"] == 0],
        "  rushed_sh_cost>=1": [r for r in rushed if r["case"]["shanten_cost"] >= 1],
        "  rushed_min_sh<=2": [r for r in rushed if r["case"]["min_shanten"] <= 2],
        "  rushed_min_sh>=3": [r for r in rushed if r["case"]["min_shanten"] >= 3],
        "  rushed_copies==1": [r for r in rushed if r["case"]["chicken_copies"] == 1],
        "  rushed_copies>=2": [r for r in rushed if r["case"]["chicken_copies"] >= 2],
        "  rushed_global_first": [r for r in rushed if r["case"]["chongfeng_mode"] == "global_first"],
        "  rushed_opening_follow": [r for r in rushed if r["case"]["chongfeng_mode"] == "opening_follow"],
        "MODEL_KEPT (all)": kept,
        "  kept_1s": [r for r in kept if r["case"]["chicken_tile"] == 18],
        "  kept_8p": [r for r in kept if r["case"]["chicken_tile"] == 16],
        "  kept_sh_cost==0": [r for r in kept if r["case"]["shanten_cost"] == 0],
        "  kept_sh_cost==0_copies==1": [r for r in kept if r["case"]["shanten_cost"] == 0 and r["case"]["chicken_copies"] == 1],
        "  kept_sh_cost==0_copies>=2": [r for r in kept if r["case"]["shanten_cost"] == 0 and r["case"]["chicken_copies"] >= 2],
        "  kept_sh_cost==0_min_sh<=2": [r for r in kept if r["case"]["shanten_cost"] == 0 and r["case"]["min_shanten"] <= 2],
        "  kept_sh_cost==0_min_sh>=3": [r for r in kept if r["case"]["shanten_cost"] == 0 and r["case"]["min_shanten"] >= 3],
        "  kept_sh_cost==0_turn==0": [r for r in kept if r["case"]["shanten_cost"] == 0 and r["case"]["player_discard_turn"] == 0],
        "  kept_sh_cost==0_turn>=1": [r for r in kept if r["case"]["shanten_cost"] == 0 and r["case"]["player_discard_turn"] >= 1],
        "  kept_sh_cost>=1": [r for r in kept if r["case"]["shanten_cost"] >= 1],
        "  kept_sh_cost>=1_min_sh<=2": [r for r in kept if r["case"]["shanten_cost"] >= 1 and r["case"]["min_shanten"] <= 2],
    }

    summary = {
        "completed_roots": len(rows),
        "total_cases": len(cases),
        "repeats": repeats,
        "buckets": {k: stats(v) for k, v in buckets.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== CHONGFENG CHICKEN COUNTERFACTUAL REPLAY SUMMARY (rush - keep) ===", flush=True)
    header = f"{'Bucket':28s} | {'N':>5s} | {'Rush%':>5s} | {'ΔScore':>7s} | {'±SE':>5s} | {'Pos%':>5s} | {'Hu':>5s} | {'Chk':>6s} | {'Resp':>5s} | {'Call%':>5s} | {'JiaoR/K':>9s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for k, st in summary["buckets"].items():
        if st["roots"] == 0:
            continue
        print(
            f"{k:28s} | {st['roots']:5d} | {100*st['cur_rush_rate']:5.1f} | "
            f"{st['mean_rush_minus_keep']:+7.3f} | {st['se']:5.3f} | {100*st['pos_rate']:5.1f} | "
            f"{st['hu']:+5.2f} | {st['chk']:+6.2f} | {st['resp']:+5.2f} | "
            f"{100*st['resp_call_rate']:5.1f} | {100*st['jiao_rush']:4.1f}/{100*st['jiao_keep']:4.1f}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--runtime", type=Path, default=Path(__file__).resolve().parents[1] / "python")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=10000)
    p.add_argument("--seed-start", type=int, default=2026120501)
    p.add_argument("--repeats", type=int, default=16)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--games-per-batch", type=int, default=32)
    p.add_argument("--roots-per-batch", type=int, default=2)
    p.add_argument("--max-rushed", type=int, default=5000)
    p.add_argument("--max-kept-sh0", type=int, default=5000)
    p.add_argument("--max-kept-sh1", type=int, default=2000)
    p.add_argument("--collect-only", action="store_true")
    args = p.parse_args()

    _bind_runtime(args.runtime)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for fast Chongfeng replay")

    args.out.mkdir(parents=True, exist_ok=True)
    roots_dir = args.out / "roots"
    roots_dir.mkdir(exist_ok=True)

    model_sha = _sha256_file(args.model)
    episodes_path = args.out / "episodes.jsonl"
    all_cases_path = args.out / "all_cases.jsonl"
    selected_path = args.out / "cases.jsonl"
    collect_done_path = args.out / "collect_completed.json"

    if not collect_done_path.exists():
        print(f"[Stage 1] Collecting {args.games} greedy selfplay games with {args.model.name}...", flush=True)
        t0 = time.perf_counter()
        all_seeds = list(range(args.seed_start, args.seed_start + args.games))
        seed_batches = [
            all_seeds[i:i + args.games_per_batch]
            for i in range(0, len(all_seeds), args.games_per_batch)
        ]
        episodes_all, cases_all = [], []

        def on_collect_done(res):
            eps, cs = res
            episodes_all.extend(eps)
            cases_all.extend(cs)
            if len(episodes_all) % 1024 < len(eps) or len(episodes_all) == args.games:
                dt = time.perf_counter() - t0
                print(
                    f"  collected {len(episodes_all)}/{args.games} games "
                    f"({len(episodes_all)/max(dt,1e-6):.1f} games/s, {len(cases_all)} chongfeng opps)",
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
        cases_all.sort(key=lambda c: (c["episode_seed"], c["decision_index"], c["chicken_tile"]))
        with episodes_path.open("w", encoding="utf-8") as f:
            for e in episodes_all:
                f.write(json.dumps(e) + "\n")
        with all_cases_path.open("w", encoding="utf-8") as f:
            for c in cases_all:
                f.write(json.dumps(c) + "\n")

        rushed_all = [c for c in cases_all if c["orig_rushed"]]
        kept_sh0_all = [c for c in cases_all if (not c["orig_rushed"]) and c["shanten_cost"] <= 0]
        kept_sh1_all = [c for c in cases_all if (not c["orig_rushed"]) and c["shanten_cost"] >= 1]
        print(
            f"[Stage 1] Done in {time.perf_counter()-t0:.1f}s: {len(episodes_all)} games -> "
            f"total={len(cases_all)} (rushed={len(rushed_all)}, kept_sh0={len(kept_sh0_all)}, kept_sh1+={len(kept_sh1_all)})",
            flush=True,
        )

        rng = random.Random(20261205)
        sel_rushed = rng.sample(rushed_all, min(len(rushed_all), args.max_rushed)) if args.max_rushed > 0 else rushed_all
        sel_k0 = rng.sample(kept_sh0_all, min(len(kept_sh0_all), args.max_kept_sh0)) if args.max_kept_sh0 > 0 else kept_sh0_all
        sel_k1 = rng.sample(kept_sh1_all, min(len(kept_sh1_all), args.max_kept_sh1)) if args.max_kept_sh1 > 0 else kept_sh1_all
        selected = sorted(
            sel_rushed + sel_k0 + sel_k1,
            key=lambda c: (c["episode_seed"], c["decision_index"], c["chicken_tile"]),
        )
        with selected_path.open("w", encoding="utf-8") as f:
            for c in selected:
                f.write(json.dumps(c) + "\n")
        collect_done_path.write_text(json.dumps({
            "model_path": str(args.model),
            "model_sha256": model_sha,
            "games": len(episodes_all),
            "total_opps": len(cases_all),
            "rushed_total": len(rushed_all),
            "kept_sh0_total": len(kept_sh0_all),
            "kept_sh1_total": len(kept_sh1_all),
            "selected_total": len(selected),
            "selected_rushed": len(sel_rushed),
            "selected_kept_sh0": len(sel_k0),
            "selected_kept_sh1": len(sel_k1),
        }, indent=2), encoding="utf-8")
        print(
            f"[Stage 1] Selected {len(selected)} stratified roots "
            f"(rushed={len(sel_rushed)}, kept_sh0={len(sel_k0)}, kept_sh1+={len(sel_k1)})",
            flush=True,
        )
    else:
        print(f"[Stage 1] Resuming from existing {collect_done_path}", flush=True)

    if args.collect_only:
        return

    episodes_by_seed = {}
    with episodes_path.open("r", encoding="utf-8") as f:
        for line in f:
            ep = json.loads(line)
            episodes_by_seed[ep["seed"]] = ep
    cases = [json.loads(line) for line in selected_path.open("r", encoding="utf-8")]

    pending_jobs = []
    for c in cases:
        out_file = roots_dir / f"{c['episode_seed']}_{c['decision_index']}_{c['chicken_tile']}.json"
        if not out_file.exists():
            pending_jobs.append((episodes_by_seed[c["episode_seed"]], c, str(out_file)))

    completed_before = len(cases) - len(pending_jobs)
    print(f"[Stage 2] Replaying {len(pending_jobs)} pending roots ({completed_before}/{len(cases)} done, repeats={args.repeats})...", flush=True)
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
            if done_now <= args.roots_per_batch or tot % 250 < args.roots_per_batch or tot == len(cases):
                dt = time.perf_counter() - t1
                rate = done_now / max(dt, 1e-6)
                eta = (len(pending_jobs) - done_now) / max(rate, 1e-6) / 60.0
                print(f"  replayed {tot}/{len(cases)} roots ({rate:.2f} roots/s, ETA {eta:.1f} min)", flush=True)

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
