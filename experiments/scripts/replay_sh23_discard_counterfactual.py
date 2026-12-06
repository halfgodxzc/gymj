"""Collect 6,000 greedy 4-seat selfplay games of the current champion model (F0164A05),
stratify 8,000 shanten=2,3 discard efficiency-miss roots across pure & trade-off strata,
and run 16x shuffled-suffix counterfactual rollouts comparing:
  - orig: champion's chosen discard (with sh == min_sh, eff < max_eff)
  - best_eff: highest effective-draw legal discard at sh == min_sh

Uses 1 GPU inference server in main process + 8 pure-CPU workers (zero torch in workers)
via fast_v4_numpy + SharedMemory (~18-20 minutes total).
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
import random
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
    middle = [int(x) for x in h.wall_tiles[: h.wall_count]]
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


def _hand_sh_eff_big(hand):
    routes = list(hand.routes)
    min_sh = min(int(r.shanten) for r in routes)
    rows = [r.effective_draws.remaining_by_tile for r in routes if int(r.shanten) == min_sh]
    eff = int(sum(max(vals) for vals in zip(*rows))) if rows else 0
    big_sh = min(
        int(routes[1].shanten),
        int(routes[2].shanten),
        *(int(fl.shanten) for fl in hand.flushes),
    )
    return min_sh, eff, big_sh


def _collect_games_batch(seeds: list[int], env, eval_features):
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
                assert enc.is_legal(choice)

                if 0 <= choice < 27 and 83 not in ids and 84 not in ids:
                    legal_d = [aid for aid in ids if 0 <= aid < 27]
                    if len(legal_d) >= 2:
                        info = {t: _hand_sh_eff_big(feat.actions[t].post_hand) for t in legal_d}
                        min_sh = min(v[0] for v in info.values())
                        c_sh, c_eff, c_big = info[choice]
                        if min_sh in (2, 3) and c_sh == min_sh:
                            same_sh = [(t, v) for t, v in info.items() if v[0] == min_sh]
                            max_eff = max(v[1] for _, v in same_sh)
                            gap = max_eff - c_eff
                            if gap >= 1:
                                best_cands = [(t, v) for t, v in same_sh if v[1] == max_eff]
                                # Tie-break best_eff: prefer non-chicken, then better big_sh, then highest champion logit
                                alt_t, alt_v = min(
                                    best_cands,
                                    key=lambda kv: (
                                        1 if kv[0] in _FIXED_CHICKENS else 0,
                                        kv[1][2],
                                        -float(logits[kv[0]]),
                                    ),
                                )
                                alt_eff, alt_big = alt_v[1], alt_v[2]
                                alt_is_chicken = alt_t in _FIXED_CHICKENS
                                orig_is_chicken = choice in _FIXED_CHICKENS
                                lose_big = alt_big > c_big
                                is_pure = (not alt_is_chicken) and (not lose_big)

                                stratum = None
                                if min_sh == 2:
                                    if is_pure and gap >= 3:
                                        stratum = "SH2_PURE_GAP>=3"
                                    elif is_pure and gap >= 1:
                                        stratum = "SH2_PURE_GAP1-2"
                                    elif (not is_pure) and gap >= 2:
                                        stratum = "SH2_TRADEOFF"
                                elif min_sh == 3:
                                    if gap >= 2:
                                        stratum = "SH3_GAP>=2"

                                if stratum is not None:
                                    hand_c = feat.observation.hand_counts
                                    g["cases"].append({
                                        "episode_seed": g["seed"],
                                        "dealer": g["dealer"],
                                        "decision_index": len(g["actions"]),
                                        "player_id": p,
                                        "stratum": stratum,
                                        "min_sh": int(min_sh),
                                        "wall_rem": int(feat.observation.wall_remaining),
                                        "orig_action_id": int(choice),
                                        "alt_action_id": int(alt_t),
                                        "orig_eff": int(c_eff),
                                        "alt_eff": int(alt_eff),
                                        "eff_gap": int(gap),
                                        "orig_big_sh": int(c_big),
                                        "alt_big_sh": int(alt_big),
                                        "lose_big": bool(lose_big),
                                        "alt_is_chicken": bool(alt_is_chicken),
                                        "orig_is_chicken": bool(orig_is_chicken),
                                        "is_pure": bool(is_pure),
                                        "orig_copies": int(hand_c[choice]),
                                        "alt_copies": int(hand_c[alt_t]),
                                        "orig_logit_margin": float(logits[choice] - logits[alt_t]),
                                    })

                g["actions"].append([p, choice])
                g["arena"].submit_action(enc.action_at(choice))

        active = next_active

    episodes = []
    all_cases = []
    for g in games:
        if g["cases"]:
            episodes.append({
                "seed": g["seed"],
                "dealer": g["dealer"],
                "actions": g["actions"],
            })
            all_cases.extend(g["cases"])
    return episodes, all_cases


def _replay_sh23_batch(batch_items, gymj, eval_features, repeats: int):
    ActionEncoder = gymj.ActionEncoder
    DecisionFeatureEncoder = gymj.DecisionFeatureEncoder

    # active item: [root_idx, rep_idx, slot(0=orig,1=alt), arena, target_player, steps]
    active = []
    root_states = []
    for root_idx, (case, ep, out_path) in enumerate(batch_items):
        dec_idx = case["decision_index"]
        target_p = case["player_id"]
        aids = (case["orig_action_id"], case["alt_action_id"])

        prefix_arena = _restore_prefix(ep, dec_idx, gymj)
        front, middle, back = _wall_parts(prefix_arena, gymj)
        rng = random.Random(case["episode_seed"] * 10007 + dec_idx * 131 + target_p)

        scores = [[None, None] for _ in range(repeats)]
        cats = [[None, None] for _ in range(repeats)]
        self_won = [[0, 0] for _ in range(repeats)]
        self_jiao = [[0, 0] for _ in range(repeats)]
        self_fp = [[0, 0] for _ in range(repeats)]

        root_states.append((case, Path(out_path), scores, cats, self_won, self_jiao, self_fp))

        for k in range(repeats):
            shuffled = list(middle)
            rng.shuffle(shuffled)
            deck = front + shuffled + back
            for slot, aid in enumerate(aids):
                a = _rebuild_with_deck(ep, dec_idx, deck, gymj)
                d = a.current_decision()
                assert int(d.player) == target_p
                enc = ActionEncoder.encode_legal_actions(d.legal_actions)
                assert enc.is_legal(aid)
                a.submit_action(enc.action_at(aid))
                active.append([root_idx, k, slot, a, target_p, 1])

    while active:
        pending = []
        next_active = []
        for item in active:
            root_idx, k, slot, a, target_p, steps = item
            while not a.finished:
                d = a.current_decision()
                enc = ActionEncoder.encode_legal_actions(d.legal_actions)
                ids = list(enc.legal_action_ids)
                if len(ids) == 1:
                    a.submit_action(enc.action_at(ids[0]))
                    item[5] += 1
                    assert item[5] < 1000
                else:
                    feat = DecisionFeatureEncoder.encode(a, int(d.player))
                    pending.append((item, enc, feat))
                    next_active.append(item)
                    break
            else:
                rs = root_states[root_idx]
                rs[2][k][slot] = int(a.round_settlement.ledger.score_deltas[target_p])
                rs[3][k][slot] = _category_breakdown(a, target_p)
                res = a.result
                if target_p in list(res.hu_players):
                    rs[4][k][slot] = 1
                ch = a.round_settlement.chicken
                if ch is not None and bool(ch.player(target_p).is_jiao):
                    rs[5][k][slot] = 1
                if res.reason.name == "RON" and int(res.fangpao_player) == target_p:
                    rs[6][k][slot] = 1

        if pending:
            all_logits = eval_features([row[2] for row in pending])
            for (item, enc, _), logits in zip(pending, all_logits):
                choice = int(np.argmax(logits))
                item[3].submit_action(enc.action_at(choice))
                item[5] += 1
                assert item[5] < 1000
        active = next_active

    for case, path, scores, cats, self_won, self_jiao, self_fp in root_states:
        assert all(row[0] is not None and row[1] is not None for row in scores)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({
                "case": case,
                "scores": scores,       # [repeats][2]: [orig, best_eff]
                "cats": cats,           # [repeats][2][5]
                "self_won": self_won,
                "self_jiao": self_jiao,
                "self_fp": self_fp,
            }),
            encoding="utf-8",
        )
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
            if mode == "collect":
                episodes, cases = _collect_games_batch(payload, env, eval_features)
                req_queue.put(("done", worker_id, (episodes, cases)))
            else:
                done_count = _replay_sh23_batch(payload, env.gymj, eval_features, repeats)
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
    agent = V4Agent.from_checkpoint(str(model_path), device="cuda", greedy=True)
    actor = agent.actor.eval()

    probe = Arena(seed=1, dealer=0)
    probe.start_round()
    sample_batch = tensorize_v4_decisions(
        [DecisionFeatureEncoder.encode(probe, int(probe.current_decision().player))]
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
            kind, wid, payload = msg
            if kind == "infer":
                pending = [(wid, payload)]
                while len(pending) < workers:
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


def _stratify(all_cases: list[dict], quotas: dict[str, int], seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_st = defaultdict(list)
    for c in all_cases:
        by_st[c["stratum"]].append(c)

    selected = []
    print("\nStrata pool sizes -> quotas:", flush=True)
    for st in ("SH2_PURE_GAP>=3", "SH2_PURE_GAP1-2", "SH2_TRADEOFF", "SH3_GAP>=2"):
        pool = list(by_st[st])
        q = quotas[st]
        rng.shuffle(pool)
        chosen = pool[: min(len(pool), q)]
        print(f"  {st:18s}: pool={len(pool):6d} -> selected={len(chosen):5d}", flush=True)
        selected.extend(chosen)
    selected.sort(key=lambda c: (c["episode_seed"], c["decision_index"], c["player_id"]))
    return selected


def _summarize(roots_dir: Path, pools: dict, total_games: int, model_path: str, model_sha: str):
    files = sorted(roots_dir.glob("root_*.json"))
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    n_rep = len(rows[0]["scores"]) if rows else 0

    sel_per_st = Counter(r["case"]["stratum"] for r in rows)
    n_seats = total_games * 4.0

    def agg(sub):
        n = len(sub)
        if n == 0:
            return None
        diffs = np.array([float(np.mean([s[1] - s[0] for s in r["scores"]])) for r in sub], dtype=np.float64)
        mean = float(diffs.mean())
        se = float(diffs.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        cats = np.array(
            [[float(np.mean([c[1][m] - c[0][m] for c in r["cats"]])) for m in range(5)] for r in sub],
            dtype=np.float64,
        ).mean(axis=0).tolist()
        w0 = 100.0 * float(np.mean([np.mean([x[0] for x in r["self_won"]]) for r in sub]))
        w1 = 100.0 * float(np.mean([np.mean([x[1] for x in r["self_won"]]) for r in sub]))
        j0 = 100.0 * float(np.mean([np.mean([x[0] for x in r["self_jiao"]]) for r in sub]))
        j1 = 100.0 * float(np.mean([np.mean([x[1] for x in r["self_jiao"]]) for r in sub]))
        fp0 = 100.0 * float(np.mean([np.mean([x[0] for x in r["self_fp"]]) for r in sub]))
        fp1 = 100.0 * float(np.mean([np.mean([x[1] for x in r["self_fp"]]) for r in sub]))
        return {
            "n": n,
            "mean": mean,
            "se": se,
            "z": mean / se if se > 1e-9 else 0.0,
            "win_pct_roots": 100.0 * float(np.mean(diffs > 0)),
            "cats": cats,
            "won": (w0, w1),
            "jiao": (j0, j1),
            "fp": (fp0, fp1),
        }

    slices = [
        ("ALL_ROOTS", rows),
        ("SH2_PURE_GAP>=3", [r for r in rows if r["case"]["stratum"] == "SH2_PURE_GAP>=3"]),
        ("SH2_PURE | gap 3..4", [r for r in rows if r["case"]["stratum"] == "SH2_PURE_GAP>=3" and r["case"]["eff_gap"] <= 4]),
        ("SH2_PURE | gap 5..6", [r for r in rows if r["case"]["stratum"] == "SH2_PURE_GAP>=3" and 5 <= r["case"]["eff_gap"] <= 6]),
        ("SH2_PURE | gap >=7", [r for r in rows if r["case"]["stratum"] == "SH2_PURE_GAP>=3" and r["case"]["eff_gap"] >= 7]),
        ("SH2_PURE_GAP1-2", [r for r in rows if r["case"]["stratum"] == "SH2_PURE_GAP1-2"]),
        ("SH2_TRADEOFF (all)", [r for r in rows if r["case"]["stratum"] == "SH2_TRADEOFF"]),
        ("SH2_TRADEOFF | lose_big ONLY", [r for r in rows if r["case"]["stratum"] == "SH2_TRADEOFF" and r["case"]["lose_big"] and not r["case"]["alt_is_chicken"]]),
        ("SH2_TRADEOFF | alt_is_chicken", [r for r in rows if r["case"]["stratum"] == "SH2_TRADEOFF" and r["case"]["alt_is_chicken"]]),
        ("SH3_GAP>=2 (all)", [r for r in rows if r["case"]["stratum"] == "SH3_GAP>=2"]),
        ("SH3_PURE | gap 2..4", [r for r in rows if r["case"]["stratum"] == "SH3_GAP>=2" and r["case"]["is_pure"] and r["case"]["eff_gap"] <= 4]),
        ("SH3_PURE | gap >=5", [r for r in rows if r["case"]["stratum"] == "SH3_GAP>=2" and r["case"]["is_pure"] and r["case"]["eff_gap"] >= 5]),
        ("SH3_TRADEOFF", [r for r in rows if r["case"]["stratum"] == "SH3_GAP>=2" and not r["case"]["is_pure"]]),
        ("PURE_ALL (sh=2,3 gap>=3)", [r for r in rows if r["case"]["is_pure"] and r["case"]["eff_gap"] >= 3]),
        ("PURE_ALL | alt_copies>=2 (break pair)", [r for r in rows if r["case"]["is_pure"] and r["case"]["eff_gap"] >= 3 and r["case"]["alt_copies"] >= 2]),
        ("PURE_ALL | alt_copies==1", [r for r in rows if r["case"]["is_pure"] and r["case"]["eff_gap"] >= 3 and r["case"]["alt_copies"] == 1]),
    ]

    # Estimate population seat-round gain if switching all positive pure buckets
    pop_gain_pure3 = 0.0
    pop_opps_pure3 = 0.0
    for r in rows:
        c = r["case"]
        if c["is_pure"] and c["eff_gap"] >= 3:
            w = pools[c["stratum"]] / max(sel_per_st[c["stratum"]], 1)
            pop_gain_pure3 += w * float(np.mean([s[1] - s[0] for s in r["scores"]]))
            pop_opps_pure3 += w

    summary = {
        "model": model_path,
        "model_sha256": model_sha,
        "total_games": total_games,
        "replayed_roots": len(rows),
        "strata_pool_counts": pools,
        "est_pop_gain_pure_gap>=3_per_seat": pop_gain_pure3 / n_seats,
        "est_pop_opps_pure_gap>=3_per_seat": pop_opps_pure3 / n_seats,
        "slices": {},
    }

    lines = [
        "# Counterfactual sh=2,3 Discard Efficiency Replay Summary",
        "",
        f"- Model: `{model_path}` (`{model_sha[:12]}`)",
        f"- Replayed roots: `{len(rows)}` × `{n_rep}` shuffled suffixes",
        f"- Population pools in `{total_games}` games: `{json.dumps(pools)}`",
        f"- **Estimated seat-round gain if fixing all PURE `sh=2,3 gap>=3`**: **`{pop_gain_pure3 / n_seats:+.4f}` pts/seat-round** (`{pop_opps_pure3 / n_seats:.3f}` opps/seat)",
        "",
        "| Slice | n | ΔEV ± SE (`best_eff - orig`) | z | Win% (orig→alt) | EndJiao% (orig→alt) | FP% (orig→alt) | ΔHu | ΔChkn | ΔResp | ΔBean | ΔCJ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, sub in slices:
        st = agg(sub)
        if st is None:
            continue
        summary["slices"][name] = st
        c = st["cats"]
        lines.append(
            f"| `{name}` | {st['n']} | `{st['mean']:+.3f} ± {st['se']:.3f}` | {st['z']:+.1f} | "
            f"{st['won'][0]:.1f}%→{st['won'][1]:.1f}% | "
            f"{st['jiao'][0]:.1f}%→{st['jiao'][1]:.1f}% | "
            f"{st['fp'][0]:.1f}%→{st['fp'][1]:.1f}% | "
            f"{c[0]:+.2f} | {c[1]:+.2f} | {c[2]:+.2f} | {c[3]:+.2f} | {c[4]:+.2f} |"
        )
    return summary, "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", default=str(Path(__file__).resolve().parents[2] / "python"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--games", type=int, default=6000)
    parser.add_argument("--seed-base", type=int, default=55000000)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--collect-batch", type=int, default=125)
    parser.add_argument("--replay-batch", type=int, default=16)
    parser.add_argument("--quota-sh2-pure3", type=int, default=3500)
    parser.add_argument("--quota-sh2-pure12", type=int, default=1000)
    parser.add_argument("--quota-sh2-trade", type=int, default=1500)
    parser.add_argument("--quota-sh3", type=int, default=2000)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    roots_dir = out_dir / "roots"
    roots_dir.mkdir(parents=True, exist_ok=True)
    _bind_runtime(args.runtime)

    model_path = Path(args.model)
    model_sha = _sha256_file(model_path)
    ep_file = out_dir / "episodes.json"
    cases_file = out_dir / "cases.json"
    meta_file = out_dir / "meta.json"

    t0 = time.perf_counter()
    if ep_file.exists() and cases_file.exists() and meta_file.exists():
        print("Resuming from existing episodes.json & cases.json ...", flush=True)
        episodes_all = json.loads(ep_file.read_text(encoding="utf-8"))
        cases = json.loads(cases_file.read_text(encoding="utf-8"))
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        pools = meta["strata_pool_counts"]
    else:
        print(f"Phase 1: Collecting {args.games} greedy selfplay games of {model_path.name} ({model_sha[:12]}) ...", flush=True)
        all_seeds = [args.seed_base + i for i in range(args.games)]
        seed_batches = [
            all_seeds[i : i + args.collect_batch]
            for i in range(0, len(all_seeds), args.collect_batch)
        ]
        episodes_all, cases_all = [], []
        done_b = [0]

        def on_collect_done(payload):
            eps, cs = payload
            episodes_all.extend(eps)
            cases_all.extend(cs)
            done_b[0] += 1
            if done_b[0] % 12 == 0 or done_b[0] == len(seed_batches):
                dt = time.perf_counter() - t0
                g_done = min(args.games, done_b[0] * args.collect_batch)
                print(
                    f"  collected {g_done}/{args.games} games ({g_done/dt:.1f} g/s, sh2/3 miss roots={len(cases_all):,})",
                    flush=True,
                )

        _run_gpu_pool(
            mode="collect",
            runtime_dir=args.runtime,
            model_path=model_path,
            batches=seed_batches,
            workers=args.workers,
            max_batch=max(args.collect_batch * 2, 256),
            repeats=args.repeats,
            on_done=on_collect_done,
        )
        episodes_all.sort(key=lambda e: e["seed"])
        cases_all.sort(key=lambda c: (c["episode_seed"], c["decision_index"], c["player_id"]))
        pools = dict(Counter(c["stratum"] for c in cases_all))
        quotas = {
            "SH2_PURE_GAP>=3": args.quota_sh2_pure3,
            "SH2_PURE_GAP1-2": args.quota_sh2_pure12,
            "SH2_TRADEOFF": args.quota_sh2_trade,
            "SH3_GAP>=2": args.quota_sh3,
        }
        cases = _stratify(cases_all, quotas, seed=20261206)
        needed_seeds = {c["episode_seed"] for c in cases}
        episodes_kept = [e for e in episodes_all if e["seed"] in needed_seeds]
        ep_file.write_text(json.dumps(episodes_kept), encoding="utf-8")
        cases_file.write_text(json.dumps(cases), encoding="utf-8")
        meta_file.write_text(
            json.dumps({
                "model": str(model_path),
                "model_sha256": model_sha,
                "games": args.games,
                "seed_base": args.seed_base,
                "repeats": args.repeats,
                "quotas": quotas,
                "strata_pool_counts": pools,
                "selected_roots": len(cases),
                "kept_episodes": len(episodes_kept),
            }, indent=2),
            encoding="utf-8",
        )
        episodes_all = episodes_kept
        print(
            f"Phase 1 done in {time.perf_counter()-t0:.1f}s: selected {len(cases)} roots across {len(episodes_all)} episodes.",
            flush=True,
        )

    ep_by_seed = {e["seed"]: e for e in episodes_all}
    todo = []
    already_done = 0
    for c in cases:
        rp = roots_dir / f"root_{c['episode_seed']}_{c['decision_index']}_{c['player_id']}.json"
        if rp.exists():
            already_done += 1
        else:
            todo.append((c, ep_by_seed[c["episode_seed"]], str(rp)))

    print(
        f"\nPhase 2: Replaying {len(todo)} roots ({already_done} already done, "
        f"{len(todo) * 2 * args.repeats:,} full games) ...",
        flush=True,
    )
    if todo:
        t1 = time.perf_counter()
        replay_batches = [todo[i : i + args.replay_batch] for i in range(0, len(todo), args.replay_batch)]
        done_roots = [already_done]

        def on_replay_done(cnt: int):
            done_roots[0] += cnt
            tot = done_roots[0]
            if (tot - already_done) % 320 < cnt or tot == len(cases):
                dt = max(time.perf_counter() - t1, 1e-6)
                rate = (tot - already_done) / dt
                eta = (len(cases) - tot) / max(rate, 1e-6) / 60.0
                print(f"  replayed {tot}/{len(cases)} roots ({rate:.2f} roots/s, ETA {eta:.1f} min)", flush=True)

        max_b = max(args.replay_batch * 2 * args.repeats + 32, 640)
        _run_gpu_pool(
            mode="replay",
            runtime_dir=args.runtime,
            model_path=model_path,
            batches=replay_batches,
            workers=args.workers,
            max_batch=max_b,
            repeats=args.repeats,
            on_done=on_replay_done,
        )
        print(f"Phase 2 done in {(time.perf_counter()-t1)/60.0:.2f} min.", flush=True)

    summary, md = _summarize(roots_dir, pools, args.games, str(model_path), model_sha)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(f"\nSaved summary to {out_dir / 'summary.md'}\n", flush=True)
    print(md, flush=True)


if __name__ == "__main__":
    main()
