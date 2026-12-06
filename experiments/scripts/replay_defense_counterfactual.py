"""Collect 10,000 4-seat greedy selfplay games of the current champion model,
stratify 10,000 high-risk public defense roots across 5 strata, and run 16x
shuffled-suffix counterfactual rollouts comparing:
  - orig: champion's actual chosen discard
  - safe_same_sh: safest strictly-safer legal discard with SAME post-shanten (if available)
  - safe_fold: safest strictly-safer legal discard with HIGHER post-shanten (folding, if available)
  - offense: more offensive risky alternative when champion already played safe (Stratum E)

Uses 1 GPU inference server in main process + N pure-CPU workers (zero torch in workers)
via fast_v4_numpy + SharedMemory.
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


def _post_sh_eff_wait(post):
    routes = list(post.routes)
    min_sh = min(int(r.shanten) for r in routes)
    rows = [r.effective_draws.remaining_by_tile for r in routes if int(r.shanten) == min_sh]
    eff_copies = sum(max(vals) for vals in zip(*rows)) if rows else 0
    live_wait = int(post.live_wait_copies) if min_sh == 0 else 0
    return min_sh, int(eff_copies), live_wait


def _extract_defense_candidate(feat, player_id: int, legal_d: list[int], choice: int, logits: np.ndarray) -> dict | None:
    """Inspect purely-public threat state and pick candidate counterfactual defense branches."""
    obs = feat.observation
    pub = feat.public_state
    prog = feat.progress

    is_hot = int(prog.hot_discard_player) == 0
    ready_kinds = obs.ready_kinds
    wall_rem = int(obs.wall_remaining)

    opp_ready = 0
    opp_bean = 0
    opp_meld2 = 0
    opp_meld3 = 0
    opp_flush2_suits = 0
    threat_rivers = []
    ready_rivers = []

    for rel in (1, 2, 3):
        qp = pub.players[rel]
        q_ready = int(ready_kinds[rel]) != 0 or bool(qp.known_tenpai_status)
        q_beans = sum(int(x) for x in qp.bean_type_counts)
        q_melds = int(qp.meld_count)
        if q_ready:
            opp_ready += 1
        if q_beans > 0:
            opp_bean += 1
        if q_melds >= 2:
            opp_meld2 += 1
        if q_melds >= 3:
            opp_meld3 += 1
        if q_melds >= 2:
            mt = qp.meld_tile_counts
            suit_has = [any(int(mt[s * 9 + r]) > 0 for r in range(9)) for s in range(3)]
            if sum(suit_has) == 1:
                opp_flush2_suits |= 1 << suit_has.index(True)
        rc = qp.river_counts
        if q_ready:
            ready_rivers.append(rc)
        if q_ready or q_beans > 0 or q_melds >= 2:
            threat_rivers.append(rc)

    any_threat = is_hot or opp_ready > 0 or opp_bean > 0 or opp_meld2 > 0
    if not any_threat:
        return None

    # Public table visible counts (exclude self concealed)
    vis_counts = obs.visible_counts
    hand_counts = obs.hand_counts
    table_vis = [max(0, int(vis_counts[t]) - int(hand_counts[t])) for t in range(27)]
    all_vis = [int(vis_counts[t]) for t in range(27)]

    # Recent 4 discards
    dc = int(obs.discard_count)
    recent_tiles = set()
    for i in range(max(0, dc - 4), dc):
        recent_tiles.add(int(obs.discards[i].tile))

    # Self exhaustive-draw / non-jiao penalty liability
    sp = pub.players[0]
    self_liability = (
        int(sp.fixed_chicken_count)
        + int(sp.chongfeng_chicken_count)
        + sum(int(x) for x in sp.bean_type_counts)
    )

    # Compute post-hand stats & public danger score for every legal discard
    tile_info = {}
    for t in legal_d:
        sh, eff, lw = _post_sh_eff_wait(feat.actions[t].post_hand)
        tv = table_vis[t]
        suit = t // 9
        rank = t % 9
        in_f2 = bool(opp_flush2_suits & (1 << suit))
        genb_all = len(threat_rivers) > 0 and all(int(rc[t]) > 0 for rc in threat_rivers)
        genb_any = any(int(rc[t]) > 0 for rc in threat_rivers)
        genb_ready = len(ready_rivers) > 0 and all(int(rc[t]) > 0 for rc in ready_rivers)
        rec_pass = t in recent_tiles

        # Suji against threatening rivers (t-3 or t+3 in same suit)
        suji = False
        if threat_rivers:
            for dr in (-3, 3):
                nr = rank + dr
                if 0 <= nr <= 8:
                    nt = suit * 9 + nr
                    if any(int(rc[nt]) > 0 for rc in threat_rivers):
                        suji = True
                        break

        # Kabe: adjacent tile has >= 3 visible copies
        kabe = False
        for dr in (-1, 1):
            nr = rank + dr
            if 0 <= nr <= 8 and all_vis[suit * 9 + nr] >= 3:
                kabe = True
                break

        d = 0.0
        if tv == 0:
            d += 3.5
        elif tv == 1:
            d += 1.5
        elif tv == 2:
            d += 0.5
        if 2 <= rank <= 6:
            d += 1.0
        elif rank in (1, 7):
            d += 0.4
        if in_f2:
            d += 2.5
        if genb_all:
            d -= 4.0
        elif genb_any:
            d -= 1.2
        if genb_ready:
            d -= 3.0
        if rec_pass:
            d -= 2.0
        if suji:
            d -= 0.6
        if kabe:
            d -= 0.5

        tile_info[t] = {
            "sh": sh,
            "eff": eff,
            "lw": lw,
            "tv": tv,
            "d": d,
            "genb": genb_all,
            "genb_ready": genb_ready,
            "rec": rec_pass,
            "in_f2": in_f2,
            "logit": float(logits[t]),
        }

    c = tile_info[choice]
    min_sh = min(v["sh"] for v in tile_info.values())
    orig_sh = c["sh"]

    # Pick safe_same_sh: same shanten as choice, meaningfully safer (d <= c.d - 1.5)
    same_cands = [
        (t, v)
        for t, v in tile_info.items()
        if t != choice and v["sh"] == orig_sh and v["d"] <= c["d"] - 1.5
    ]
    safe_same_sh = None
    if same_cands:
        # Safest first (bucketed to 0.5), then highest eff/lw, then highest model logit
        safe_same_sh = min(
            same_cands,
            key=lambda kv: (round(kv[1]["d"] * 2.0), -kv[1]["eff"], -kv[1]["lw"], -kv[1]["logit"]),
        )[0]

    # Pick safe_fold: higher shanten than choice, meaningfully safer than both choice and safe_same_sh
    fold_thresh = (
        min(c["d"] - 2.0, tile_info[safe_same_sh]["d"] - 1.0)
        if safe_same_sh is not None
        else c["d"] - 2.0
    )
    fold_cands = [
        (t, v)
        for t, v in tile_info.items()
        if t != choice and v["sh"] > orig_sh and v["d"] <= fold_thresh
    ]
    safe_fold = None
    if fold_cands:
        safe_fold = min(
            fold_cands,
            key=lambda kv: (round(kv[1]["d"] * 2.0), kv[1]["sh"], -kv[1]["eff"], -kv[1]["logit"]),
        )[0]

    # Reverse-direction check (Stratum E): champion already chose a safe tile, is there a noticeably more offensive risky tile?
    offense_alt = None
    orig_is_safe = (not c["in_f2"]) and (c["genb"] or c["genb_ready"] or c["rec"] or c["tv"] >= 2)
    if orig_is_safe and safe_same_sh is None and safe_fold is None:
        off_cands = [
            (t, v)
            for t, v in tile_info.items()
            if t != choice
            and v["d"] >= c["d"] + 2.0
            and (v["sh"] < orig_sh or (v["sh"] == orig_sh and v["eff"] >= c["eff"] + 3))
        ]
        if off_cands:
            offense_alt = min(
                off_cands,
                key=lambda kv: (kv[1]["sh"], -kv[1]["eff"], -kv[1]["lw"], -kv[1]["logit"]),
            )[0]

    branches = [{"role": "orig", "action_id": int(choice), "sh": c["sh"], "eff": c["eff"], "lw": c["lw"], "tv": c["tv"], "danger": round(c["d"], 2)}]
    if safe_same_sh is not None:
        v = tile_info[safe_same_sh]
        branches.append({"role": "safe_same_sh", "action_id": int(safe_same_sh), "sh": v["sh"], "eff": v["eff"], "lw": v["lw"], "tv": v["tv"], "danger": round(v["d"], 2)})
    if safe_fold is not None:
        v = tile_info[safe_fold]
        branches.append({"role": "safe_fold", "action_id": int(safe_fold), "sh": v["sh"], "eff": v["eff"], "lw": v["lw"], "tv": v["tv"], "danger": round(v["d"], 2)})
    if offense_alt is not None:
        v = tile_info[offense_alt]
        branches.append({"role": "offense", "action_id": int(offense_alt), "sh": v["sh"], "eff": v["eff"], "lw": v["lw"], "tv": v["tv"], "danger": round(v["d"], 2)})

    if len(branches) < 2:
        return None

    # Assign primary stratum
    if is_hot and (safe_same_sh is not None or safe_fold is not None):
        stratum = "A_HOT_CANNON"
    elif opp_ready > 0 and (safe_same_sh is not None or safe_fold is not None):
        stratum = "B_OPP_READY"
    elif safe_same_sh is not None:
        stratum = "C_SAME_SH_SAFE"
    elif safe_fold is not None and wall_rem <= 28:
        stratum = "D_FOLD_LATE"
    elif offense_alt is not None:
        stratum = "E_SAFE_VS_OFFENSE"
    else:
        return None

    return {
        "player_id": int(player_id),
        "stratum": stratum,
        "wall_rem": wall_rem,
        "is_hot": is_hot,
        "opp_ready": opp_ready,
        "opp_bean": opp_bean,
        "opp_meld2": opp_meld2,
        "opp_meld3": opp_meld3,
        "opp_flush2": opp_flush2_suits != 0,
        "self_min_sh": min_sh,
        "orig_sh": orig_sh,
        "orig_tv": c["tv"],
        "orig_danger": round(c["d"], 2),
        "self_liability": self_liability,
        "branches": branches,
    }


def _collect_games_batch(seeds: list[int], env, eval_features):
    """Play greedy 4-seat selfplay games and extract high-risk defense root candidates."""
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
                        cand = _extract_defense_candidate(feat, p, legal_d, choice, logits)
                        if cand is not None:
                            cand["episode_seed"] = g["seed"]
                            cand["dealer"] = g["dealer"]
                            cand["decision_index"] = len(g["actions"])
                            g["cases"].append(cand)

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


def _replay_defense_batch(batch_items, gymj, eval_features, repeats: int):
    """Run 16x shuffled-suffix counterfactual rollouts for a batch of defense roots."""
    ActionEncoder = gymj.ActionEncoder
    DecisionFeatureEncoder = gymj.DecisionFeatureEncoder

    # active items: [root_idx, rep_idx, branch_idx, arena, target_player, steps, root_action_submitted_seq]
    active = []
    root_states = []
    for root_idx, (case, ep, out_path) in enumerate(batch_items):
        dec_idx = case["decision_index"]
        target_p = case["player_id"]
        branches = case["branches"]
        nb = len(branches)

        prefix_arena = _restore_prefix(ep, dec_idx, gymj)
        front, middle, back = _wall_parts(prefix_arena, gymj)
        rng = random.Random(case["episode_seed"] * 10007 + dec_idx * 131 + target_p)

        scores = [[None] * nb for _ in range(repeats)]
        cats = [[None] * nb for _ in range(repeats)]
        imm_ron = [[0] * nb for _ in range(repeats)]
        ev_ron = [[0] * nb for _ in range(repeats)]
        self_won = [[0] * nb for _ in range(repeats)]
        self_jiao = [[0] * nb for _ in range(repeats)]

        root_states.append((case, Path(out_path), scores, cats, imm_ron, ev_ron, self_won, self_jiao))

        for k in range(repeats):
            shuffled = list(middle)
            rng.shuffle(shuffled)
            deck = front + shuffled + back
            for b_idx, br in enumerate(branches):
                a = _rebuild_with_deck(ep, dec_idx, deck, gymj)
                d = a.current_decision()
                assert int(d.player) == target_p
                enc = ActionEncoder.encode_legal_actions(d.legal_actions)
                aid = br["action_id"]
                assert enc.is_legal(aid)
                a.submit_action(enc.action_at(aid))
                # Track discard count right after our root discard so we know if RON happens IMMEDIATELY
                root_discards_after = sum(1 for e in a.history if e.action.type.name == "DISCARD")
                active.append([root_idx, k, b_idx, a, target_p, 1, root_discards_after])

    while active:
        pending = []
        next_active = []
        for item in active:
            root_idx, k, b_idx, a, target_p, steps, root_dc = item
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
                s_deltas = a.round_settlement.ledger.score_deltas
                rs[2][k][b_idx] = int(s_deltas[target_p])
                rs[3][k][b_idx] = _category_breakdown(a, target_p)
                res = a.result
                if res.reason.name == "RON" and int(res.fangpao_player) == target_p:
                    rs[5][k][b_idx] = 1
                    end_dc = sum(1 for e in a.history if e.action.type.name == "DISCARD")
                    if end_dc == root_dc:
                        rs[4][k][b_idx] = 1
                if target_p in list(res.hu_players):
                    rs[6][k][b_idx] = 1
                ch = a.round_settlement.chicken
                if ch is not None and bool(ch.player(target_p).is_jiao):
                    rs[7][k][b_idx] = 1

        if pending:
            all_logits = eval_features([row[2] for row in pending])
            for (item, enc, _), logits in zip(pending, all_logits):
                choice = int(np.argmax(logits))
                item[3].submit_action(enc.action_at(choice))
                item[5] += 1
                assert item[5] < 1000
        active = next_active

    for case, path, scores, cats, imm_ron, ev_ron, self_won, self_jiao in root_states:
        assert all(all(v is not None for v in row) for row in scores)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({
                "case": case,
                "scores": scores,        # [repeats][n_branches]
                "cats": cats,            # [repeats][n_branches][5]
                "imm_ron": imm_ron,      # [repeats][n_branches]
                "ev_ron": ev_ron,        # [repeats][n_branches]
                "self_won": self_won,    # [repeats][n_branches]
                "self_jiao": self_jiao,  # [repeats][n_branches]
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
                done_count = _replay_defense_batch(payload, env.gymj, eval_features, repeats)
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


def _stratify_cases(all_cases: list[dict], quotas: dict[str, int], rng_seed: int) -> list[dict]:
    """Stratified sampling across the 5 defense strata, prioritizing higher-value sub-buckets within C & D."""
    rng = random.Random(rng_seed)
    by_stratum = defaultdict(list)
    for c in all_cases:
        by_stratum[c["stratum"]].append(c)

    selected = []
    print("\nStrata pool sizes -> quotas:", flush=True)
    for st in ("A_HOT_CANNON", "B_OPP_READY", "C_SAME_SH_SAFE", "D_FOLD_LATE", "E_SAFE_VS_OFFENSE"):
        pool = by_stratum[st]
        q = quotas[st]
        if len(pool) <= q:
            chosen = list(pool)
        elif st == "C_SAME_SH_SAFE":
            # Sub-stratify C to ensure strong coverage of high-damage SH=1 / opp_bean / late wall
            hi = [c for c in pool if (c["orig_sh"] >= 1 and c["wall_rem"] <= 24) or (c["opp_bean"] > 0 and c["wall_rem"] <= 24)]
            lo = [c for c in pool if not ((c["orig_sh"] >= 1 and c["wall_rem"] <= 24) or (c["opp_bean"] > 0 and c["wall_rem"] <= 24))]
            rng.shuffle(hi)
            rng.shuffle(lo)
            take_hi = min(len(hi), int(q * 0.65))
            take_lo = min(len(lo), q - take_hi)
            chosen = hi[:take_hi] + lo[:take_lo]
            if len(chosen) < q:
                rem = hi[take_hi:] + lo[take_lo:]
                chosen += rem[: q - len(chosen)]
        elif st == "D_FOLD_LATE":
            # Focus 75% on SH>=1 (non-jiao folding) and 25% on SH=0 (confirm tenpai protection)
            sh1 = [c for c in pool if c["orig_sh"] >= 1]
            sh0 = [c for c in pool if c["orig_sh"] == 0]
            rng.shuffle(sh1)
            rng.shuffle(sh0)
            take_sh1 = min(len(sh1), int(q * 0.75))
            take_sh0 = min(len(sh0), q - take_sh1)
            chosen = sh1[:take_sh1] + sh0[:take_sh0]
            if len(chosen) < q:
                rem = sh1[take_sh1:] + sh0[take_sh0:]
                chosen += rem[: q - len(chosen)]
        else:
            rng.shuffle(pool)
            chosen = pool[:q]
        print(f"  {st:20s}: pool={len(pool):6d} -> selected={len(chosen):5d}", flush=True)
        selected.extend(chosen)

    selected.sort(key=lambda c: (c["episode_seed"], c["decision_index"], c["player_id"]))
    return selected


def _summarize_results(roots_dir: Path, strata_pool_counts: dict, total_games: int, model_path: str, model_sha: str) -> tuple[dict, str]:
    files = sorted(roots_dir.glob("root_*.json"))
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in files]

    def agg_pair(sub_rows, target_role: str):
        diffs = []
        cat_diffs = []
        orig_imm, alt_imm = [], []
        orig_ev, alt_ev = [], []
        orig_jiao, alt_jiao = [], []
        orig_win, alt_win = [], []
        for r in sub_rows:
            roles = [b["role"] for b in r["case"]["branches"]]
            if target_role not in roles:
                continue
            j = roles.index(target_role)
            sc = r["scores"]
            ct = r["cats"]
            d_mean = float(np.mean([row[j] - row[0] for row in sc]))
            diffs.append(d_mean)
            cd = [float(np.mean([row[j][m] - row[0][m] for row in ct])) for m in range(5)]
            cat_diffs.append(cd)
            orig_imm.append(float(np.mean([row[0] for row in r["imm_ron"]])))
            alt_imm.append(float(np.mean([row[j] for row in r["imm_ron"]])))
            orig_ev.append(float(np.mean([row[0] for row in r["ev_ron"]])))
            alt_ev.append(float(np.mean([row[j] for row in r["ev_ron"]])))
            orig_jiao.append(float(np.mean([row[0] for row in r["self_jiao"]])))
            alt_jiao.append(float(np.mean([row[j] for row in r["self_jiao"]])))
            orig_win.append(float(np.mean([row[0] for row in r["self_won"]])))
            alt_win.append(float(np.mean([row[j] for row in r["self_won"]])))
        n = len(diffs)
        if n == 0:
            return None
        arr = np.asarray(diffs, dtype=np.float64)
        mean = float(arr.mean())
        se = float(arr.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        cats_mean = np.asarray(cat_diffs, dtype=np.float64).mean(axis=0).tolist()
        return {
            "n": n,
            "mean": mean,
            "se": se,
            "z": mean / se if se > 1e-9 else 0.0,
            "win_pct": 100.0 * float(np.mean(arr > 0)),
            "cats": cats_mean,  # [hu, chicken, resp, bean, cha_jiao]
            "orig_imm_ron": 100.0 * float(np.mean(orig_imm)),
            "alt_imm_ron": 100.0 * float(np.mean(alt_imm)),
            "orig_ev_ron": 100.0 * float(np.mean(orig_ev)),
            "alt_ev_ron": 100.0 * float(np.mean(alt_ev)),
            "orig_jiao": 100.0 * float(np.mean(orig_jiao)),
            "alt_jiao": 100.0 * float(np.mean(alt_jiao)),
            "orig_win": 100.0 * float(np.mean(orig_win)),
            "alt_win": 100.0 * float(np.mean(alt_win)),
        }

    slices = [
        ("ALL_ROOTS", rows),
        ("A_HOT_CANNON", [r for r in rows if r["case"]["stratum"] == "A_HOT_CANNON"]),
        ("A_HOT_CANNON | SH=0", [r for r in rows if r["case"]["stratum"] == "A_HOT_CANNON" and r["case"]["orig_sh"] == 0]),
        ("A_HOT_CANNON | SH>=1", [r for r in rows if r["case"]["stratum"] == "A_HOT_CANNON" and r["case"]["orig_sh"] >= 1]),
        ("B_OPP_READY", [r for r in rows if r["case"]["stratum"] == "B_OPP_READY"]),
        ("B_OPP_READY | SH=0", [r for r in rows if r["case"]["stratum"] == "B_OPP_READY" and r["case"]["orig_sh"] == 0]),
        ("B_OPP_READY | SH=1", [r for r in rows if r["case"]["stratum"] == "B_OPP_READY" and r["case"]["orig_sh"] == 1]),
        ("B_OPP_READY | SH>=2", [r for r in rows if r["case"]["stratum"] == "B_OPP_READY" and r["case"]["orig_sh"] >= 2]),
        ("C_SAME_SH_SAFE", [r for r in rows if r["case"]["stratum"] == "C_SAME_SH_SAFE"]),
        ("C_SAME_SH | SH=0", [r for r in rows if r["case"]["stratum"] == "C_SAME_SH_SAFE" and r["case"]["orig_sh"] == 0]),
        ("C_SAME_SH | SH=1", [r for r in rows if r["case"]["stratum"] == "C_SAME_SH_SAFE" and r["case"]["orig_sh"] == 1]),
        ("C_SAME_SH | SH>=2", [r for r in rows if r["case"]["stratum"] == "C_SAME_SH_SAFE" and r["case"]["orig_sh"] >= 2]),
        ("C_SAME_SH | BEAN & WALL<=24", [r for r in rows if r["case"]["stratum"] == "C_SAME_SH_SAFE" and r["case"]["opp_bean"] > 0 and r["case"]["wall_rem"] <= 24]),
        ("C_SAME_SH | SH=1 & WALL<=24", [r for r in rows if r["case"]["stratum"] == "C_SAME_SH_SAFE" and r["case"]["orig_sh"] == 1 and r["case"]["wall_rem"] <= 24]),
        ("D_FOLD_LATE", [r for r in rows if r["case"]["stratum"] == "D_FOLD_LATE"]),
        ("D_FOLD_LATE | SH=0", [r for r in rows if r["case"]["stratum"] == "D_FOLD_LATE" and r["case"]["orig_sh"] == 0]),
        ("D_FOLD_LATE | SH=1", [r for r in rows if r["case"]["stratum"] == "D_FOLD_LATE" and r["case"]["orig_sh"] == 1]),
        ("D_FOLD_LATE | SH>=2", [r for r in rows if r["case"]["stratum"] == "D_FOLD_LATE" and r["case"]["orig_sh"] >= 2]),
        ("D_FOLD_LATE | SH=1 & LIAB=0", [r for r in rows if r["case"]["stratum"] == "D_FOLD_LATE" and r["case"]["orig_sh"] == 1 and r["case"]["self_liability"] == 0]),
        ("D_FOLD_LATE | SH=1 & LIAB>=1", [r for r in rows if r["case"]["stratum"] == "D_FOLD_LATE" and r["case"]["orig_sh"] == 1 and r["case"]["self_liability"] >= 1]),
        ("D_FOLD_LATE | BEAN & WALL<=20", [r for r in rows if r["case"]["stratum"] == "D_FOLD_LATE" and r["case"]["opp_bean"] > 0 and r["case"]["wall_rem"] <= 20]),
        ("ALL | SH=0 & WALL<=20", [r for r in rows if r["case"]["orig_sh"] == 0 and r["case"]["wall_rem"] <= 20]),
        ("ALL | SH=1 & WALL<=20", [r for r in rows if r["case"]["orig_sh"] == 1 and r["case"]["wall_rem"] <= 20]),
        ("E_SAFE_VS_OFFENSE", [r for r in rows if r["case"]["stratum"] == "E_SAFE_VS_OFFENSE"]),
    ]

    summary = {
        "model": model_path,
        "model_sha256": model_sha,
        "total_games": total_games,
        "replayed_roots": len(rows),
        "strata_pool_counts": strata_pool_counts,
        "safe_same_sh": {},
        "safe_fold": {},
        "offense": {},
    }

    n_rep = len(rows[0]["scores"]) if rows else 0
    lines = [
        "# Counterfactual Defense Replay Summary",
        "",
        f"- Model: `{model_path}` (`{model_sha[:12]}`)",
        f"- Replayed roots: `{len(rows)}` × `{n_rep}` shuffled suffixes",
        f"- Population pools in `{total_games}` games: `{json.dumps(strata_pool_counts)}`",
        "",
    ]

    for role, title in (
        ("safe_same_sh", "## 1. Same-Shanten Safe Tile (`safe_same_sh - orig`)"),
        ("safe_fold", "## 2. Folding to Safer Tile (`safe_fold - orig`)"),
        ("offense", "## 3. Reverse Check: Pushing Risky Offense when Champion Played Safe (`offense - orig`)"),
    ):
        lines += [
            title,
            "",
            "| Slice | n | ΔEV ± SE | z | ImmRon% (orig→alt) | EvRon% (orig→alt) | EndJiao% (orig→alt) | ΔHu | ΔChkn | ΔResp | ΔBean | ΔCJ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, sub in slices:
            st = agg_pair(sub, role)
            if st is None:
                continue
            summary[role][name] = st
            c = st["cats"]
            lines.append(
                f"| `{name}` | {st['n']} | `{st['mean']:+.3f} ± {st['se']:.3f}` | {st['z']:+.1f} | "
                f"{st['orig_imm_ron']:.1f}%→{st['alt_imm_ron']:.1f}% | "
                f"{st['orig_ev_ron']:.1f}%→{st['alt_ev_ron']:.1f}% | "
                f"{st['orig_jiao']:.1f}%→{st['alt_jiao']:.1f}% | "
                f"{c[0]:+.2f} | {c[1]:+.2f} | {c[2]:+.2f} | {c[3]:+.2f} | {c[4]:+.2f} |"
            )
        lines.append("")

    return summary, "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", default=str(Path(__file__).resolve().parents[2] / "python"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--games", type=int, default=10000)
    parser.add_argument("--seed-base", type=int, default=88000000)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--collect-batch", type=int, default=125)
    parser.add_argument("--replay-batch", type=int, default=12)
    parser.add_argument("--quota-hot", type=int, default=2000)
    parser.add_argument("--quota-ready", type=int, default=2000)
    parser.add_argument("--quota-same-sh", type=int, default=3200)
    parser.add_argument("--quota-fold", type=int, default=2000)
    parser.add_argument("--quota-offense", type=int, default=800)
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
        strata_pool_counts = meta["strata_pool_counts"]
    else:
        print(f"Phase 1: Collecting {args.games} greedy selfplay games of {model_path.name} ({model_sha[:12]}) ...", flush=True)
        all_seeds = [args.seed_base + i for i in range(args.games)]
        seed_batches = [
            all_seeds[i : i + args.collect_batch]
            for i in range(0, len(all_seeds), args.collect_batch)
        ]
        episodes_all = []
        cases_all = []
        done_b = [0]

        def on_collect_done(payload):
            eps, cs = payload
            episodes_all.extend(eps)
            cases_all.extend(cs)
            done_b[0] += 1
            if done_b[0] % 16 == 0 or done_b[0] == len(seed_batches):
                dt = time.perf_counter() - t0
                g_done = min(args.games, done_b[0] * args.collect_batch)
                print(
                    f"  collected {g_done}/{args.games} games ({g_done/dt:.1f} g/s, candidate roots={len(cases_all):,})",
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
        strata_pool_counts = dict(Counter(c["stratum"] for c in cases_all))

        quotas = {
            "A_HOT_CANNON": args.quota_hot,
            "B_OPP_READY": args.quota_ready,
            "C_SAME_SH_SAFE": args.quota_same_sh,
            "D_FOLD_LATE": args.quota_fold,
            "E_SAFE_VS_OFFENSE": args.quota_offense,
        }
        cases = _stratify_cases(cases_all, quotas, rng_seed=20261206)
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
                "strata_pool_counts": strata_pool_counts,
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

    # Phase 2: Counterfactual 16x shuffled-suffix rollouts
    ep_by_seed = {e["seed"]: e for e in episodes_all}
    todo = []
    already_done = 0
    for c in cases:
        rp = roots_dir / f"root_{c['episode_seed']}_{c['decision_index']}_{c['player_id']}.json"
        if rp.exists():
            already_done += 1
        else:
            todo.append((c, ep_by_seed[c["episode_seed"]], str(rp)))

    total_branches = sum(len(c["branches"]) for c, _, _ in todo)
    print(
        f"\nPhase 2: Replaying {len(todo)} roots ({already_done} already done, "
        f"{total_branches:,} branches x {args.repeats} = {total_branches * args.repeats:,} full games) ...",
        flush=True,
    )

    if todo:
        t1 = time.perf_counter()
        replay_batches = [
            todo[i : i + args.replay_batch]
            for i in range(0, len(todo), args.replay_batch)
        ]
        done_roots = [already_done]

        def on_replay_done(cnt: int):
            done_roots[0] += cnt
            tot = done_roots[0]
            if (tot - already_done) % 240 < cnt or tot == len(cases):
                dt = max(time.perf_counter() - t1, 1e-6)
                rate = (tot - already_done) / dt
                eta = (len(cases) - tot) / max(rate, 1e-6) / 60.0
                print(
                    f"  replayed {tot}/{len(cases)} roots ({rate:.2f} roots/s, ETA {eta:.1f} min)",
                    flush=True,
                )

        # Max concurrent games per worker = replay_batch * 3 * repeats
        max_b = max(args.replay_batch * 3 * args.repeats + 32, 640)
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

    summary, md = _summarize_results(roots_dir, strata_pool_counts, args.games, str(model_path), model_sha)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(f"\nSaved summary to {out_dir / 'summary.md'}", flush=True)
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
