"""Collect 6,000 greedy 4-seat selfplay games of the current champion model (sh23-v5 / 4206540B),
stratify 8,000 Pon decision roots across SH_SAME gray-zone, 1s/8p fixed-chicken SH_SAME,
and SH_IMPROVE gray-zone strata, and run 16x shuffled-suffix counterfactual rollouts comparing:
  - orig: champion's chosen action (PON=81 or PASS=85)
  - alt:  opposite action (PASS=85 or PON=81)

Uses 1 GPU inference server in main process + 8 pure-CPU workers (zero torch in workers)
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
_FIXED_CHICKENS = (16, 18)  # 8p=16, 1s=18
_PON = 81
_PASS = 85
_TSUMO = 83
_RON = 84

STRATA_ORDER = (
    "SAME_EFF_GAIN>=4",
    "SAME_EFF_GAIN_1_3",
    "SAME_EFF_ZERO",
    "SAME_EFF_LOSS_1_3",
    "SAME_EFF_LOSS<=-4",
    "CHICKEN_SH_SAME",
    "IMPROVE_PASS",
    "IMPROVE_PON_GRAY",
)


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


def _hand_metrics(hand):
    routes = list(hand.routes)
    min_sh = min(int(r.shanten) for r in routes)
    rows = [r.effective_draws.remaining_by_tile for r in routes if int(r.shanten) == min_sh]
    eff = int(sum(max(vals) for vals in zip(*rows))) if rows else 0
    ddz_sh = int(routes[1].shanten)
    sp_sh = int(routes[2].shanten)
    flush_sh = min(int(fl.shanten) for fl in hand.flushes)
    big_sh = min(ddz_sh, sp_sh, flush_sh)
    lw = int(hand.live_wait_copies)
    max_hu = 0
    if min_sh == 0:
        for w in hand.wait_values:
            if int(w.remaining_copies) > 0:
                pts = int(w.base_hu_points)
                if pts > max_hu:
                    max_hu = pts
    return min_sh, eff, lw, max_hu, ddz_sh, sp_sh, flush_sh, big_sh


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

                # Capture every PON vs PASS decision (no legal Hu, champion chose PON or PASS)
                if (
                    _PON in ids
                    and _PASS in ids
                    and _RON not in ids
                    and _TSUMO not in ids
                    and choice in (_PON, _PASS)
                    and feat.pon_follow_up.available
                ):
                    pre_sh, pre_eff, pre_lw, pre_max_hu, pre_ddz, pre_7p, pre_fl, pre_big = _hand_metrics(
                        feat.public_state.hand
                    )
                    post_list = []
                    for t_idx, legal_t in enumerate(feat.pon_follow_up.discard_mask):
                        if legal_t:
                            post_list.append(_hand_metrics(feat.pon_follow_up.post_discard_hands[t_idx]))
                    if post_list:
                        post_min_sh = min(m[0] for m in post_list)
                        same_min = [m for m in post_list if m[0] == post_min_sh]
                        post_eff = max(m[1] for m in same_min)
                        post_lw = max(m[2] for m in same_min) if post_min_sh == 0 else 0
                        post_max_hu = max(m[3] for m in same_min) if post_min_sh == 0 else 0
                        post_ddz = min(m[4] for m in post_list)
                        post_fl = min(m[6] for m in post_list)
                        post_big = min(m[7] for m in post_list)

                        sh_delta = post_min_sh - pre_sh
                        eff_delta = post_eff - pre_eff
                        lw_delta = post_lw - pre_lw if (pre_sh == 0 and post_min_sh == 0) else 0
                        big_delta = post_big - pre_big
                        ddz_delta = post_ddz - pre_ddz
                        breaks_7p = (pre_7p <= pre_sh) and (int(feat.public_state.players[0].meld_count) == 0)

                        pon_tile = int(feat.actions[_PON].semantics.tile)
                        rel_source = int(feat.actions[_PON].semantics.relative_source)
                        is_fixed_chicken = pon_tile in _FIXED_CHICKENS

                        players = feat.public_state.players
                        ever_disc = sum(
                            int(pl.river_counts[pon_tile]) + int(pl.called_discard_counts[pon_tile])
                            for pl in players
                        )
                        ever_meld = sum(int(pl.meld_tile_counts[pon_tile]) for pl in players)
                        is_resp_chicken_pon = is_fixed_chicken and (ever_disc <= 1) and (ever_meld == 0)

                        self_melds = int(players[0].meld_count)
                        any_opp_ready = any(int(feat.observation.ready_kinds[s]) != 0 for s in (1, 2, 3))
                        any_opp_bean = any(sum(int(x) for x in players[s].bean_type_counts) > 0 for s in (1, 2, 3))
                        orig_is_pon = choice == _PON
                        alt_action = _PASS if orig_is_pon else _PON

                        stratum = None
                        if sh_delta == 0:
                            if is_fixed_chicken:
                                stratum = "CHICKEN_SH_SAME"
                            elif eff_delta >= 4:
                                stratum = "SAME_EFF_GAIN>=4"
                            elif eff_delta >= 1:
                                stratum = "SAME_EFF_GAIN_1_3"
                            elif eff_delta == 0:
                                stratum = "SAME_EFF_ZERO"
                            elif eff_delta >= -3:
                                stratum = "SAME_EFF_LOSS_1_3"
                            else:
                                stratum = "SAME_EFF_LOSS<=-4"
                        elif sh_delta < 0:
                            if not orig_is_pon:
                                stratum = "IMPROVE_PASS"
                            elif pre_sh >= 2 or breaks_7p:
                                stratum = "IMPROVE_PON_GRAY"

                        if stratum is not None:
                            g["cases"].append({
                                "episode_seed": g["seed"],
                                "dealer": g["dealer"],
                                "decision_index": len(g["actions"]),
                                "player_id": p,
                                "stratum": stratum,
                                "orig_action_id": int(choice),
                                "alt_action_id": int(alt_action),
                                "orig_is_pon": bool(orig_is_pon),
                                "orig_pon_margin": float(logits[_PON] - logits[_PASS]),
                                "pon_tile": int(pon_tile),
                                "rel_source": int(rel_source),
                                "is_fixed_chicken": bool(is_fixed_chicken),
                                "is_resp_chicken_pon": bool(is_resp_chicken_pon),
                                "pre_sh": int(pre_sh),
                                "post_sh": int(post_min_sh),
                                "sh_delta": int(sh_delta),
                                "pre_eff": int(pre_eff),
                                "post_eff": int(post_eff),
                                "eff_delta": int(eff_delta),
                                "pre_lw": int(pre_lw),
                                "post_lw": int(post_lw),
                                "lw_delta": int(lw_delta),
                                "pre_max_hu": int(pre_max_hu),
                                "post_max_hu": int(post_max_hu),
                                "pre_ddz_sh": int(pre_ddz),
                                "post_ddz_sh": int(post_ddz),
                                "ddz_delta": int(ddz_delta),
                                "pre_7p_sh": int(pre_7p),
                                "breaks_7p": bool(breaks_7p),
                                "pre_fl_sh": int(pre_fl),
                                "post_fl_sh": int(post_fl),
                                "pre_big_sh": int(pre_big),
                                "post_big_sh": int(post_big),
                                "big_delta": int(big_delta),
                                "self_melds": int(self_melds),
                                "wall_rem": int(feat.observation.wall_remaining),
                                "any_opp_ready": bool(any_opp_ready),
                                "any_opp_bean": bool(any_opp_bean),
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


def _replay_pon_batch(batch_items, gymj, eval_features, repeats: int):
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
                "scores": scores,       # [repeats][2]: [orig, alt]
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
                done_count = _replay_pon_batch(payload, env.gymj, eval_features, repeats)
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
    for st in STRATA_ORDER:
        pool = list(by_st[st])
        q = quotas[st]
        rng.shuffle(pool)
        chosen = pool[: min(len(pool), q)]
        print(f"  {st:20s}: pool={len(pool):6d} -> selected={len(chosen):5d}", flush=True)
        selected.extend(chosen)
    selected.sort(key=lambda c: (c["episode_seed"], c["decision_index"], c["player_id"]))
    return selected


def _summarize(roots_dir: Path, pools: dict, total_games: int, model_path: str, model_sha: str):
    files = sorted(roots_dir.glob("root_*.json"))
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    n_rep = len(rows[0]["scores"]) if rows else 0
    sel_per_st = Counter(r["case"]["stratum"] for r in rows)
    n_seats = total_games * 4.0

    def agg(sub, mode: str = "flip"):
        """mode='flip': alt - orig; mode='pon_vs_pass': PON - PASS."""
        n = len(sub)
        if n == 0:
            return None
        diffs = []
        cat_diffs = []
        w_a, w_b, j_a, j_b, f_a, f_b = [], [], [], [], [], []
        for r in sub:
            orig_pon = bool(r["case"]["orig_is_pon"])
            if mode == "flip":
                # slot 1 (alt) - slot 0 (orig)
                s_idx, b_idx = 1, 0
            else:
                # PON - PASS
                s_idx, b_idx = (0, 1) if orig_pon else (1, 0)
            diffs.append(float(np.mean([s[s_idx] - s[b_idx] for s in r["scores"]])))
            cat_diffs.append([float(np.mean([c[s_idx][m] - c[b_idx][m] for c in r["cats"]])) for m in range(5)])
            w_a.append(float(np.mean([x[b_idx] for x in r["self_won"]])))
            w_b.append(float(np.mean([x[s_idx] for x in r["self_won"]])))
            j_a.append(float(np.mean([x[b_idx] for x in r["self_jiao"]])))
            j_b.append(float(np.mean([x[s_idx] for x in r["self_jiao"]])))
            f_a.append(float(np.mean([x[b_idx] for x in r["self_fp"]])))
            f_b.append(float(np.mean([x[s_idx] for x in r["self_fp"]])))
        diffs_np = np.array(diffs, dtype=np.float64)
        mean = float(diffs_np.mean())
        se = float(diffs_np.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        cats = np.array(cat_diffs, dtype=np.float64).mean(axis=0).tolist()
        pop_ev = 0.0
        pop_occ = 0.0
        for r, d in zip(sub, diffs):
            st = r["case"]["stratum"]
            w = pools[st] / max(sel_per_st[st], 1)
            pop_ev += w * d
            pop_occ += w
        return {
            "n": n,
            "mean": mean,
            "se": se,
            "z": mean / se if se > 1e-9 else 0.0,
            "pop_occ_per_sr": pop_occ / n_seats,
            "pop_ev_per_sr": pop_ev / n_seats,
            "cats": cats,
            "won": (100.0 * float(np.mean(w_a)), 100.0 * float(np.mean(w_b))),
            "jiao": (100.0 * float(np.mean(j_a)), 100.0 * float(np.mean(j_b))),
            "fp": (100.0 * float(np.mean(f_a)), 100.0 * float(np.mean(f_b))),
        }

    # Table 1: Flip Champion Decision (alt - orig) by stratum & champion choice (PON vs PASS)
    flip_slices = [
        ("ALL_ROOTS", rows),
        ("CHICKEN_SH_SAME | champ=PASS (flip->PON)", [r for r in rows if r["case"]["stratum"] == "CHICKEN_SH_SAME" and not r["case"]["orig_is_pon"]]),
        ("CHICKEN_SH_SAME | champ=PON (flip->PASS)", [r for r in rows if r["case"]["stratum"] == "CHICKEN_SH_SAME" and r["case"]["orig_is_pon"]]),
        ("CHICKEN_SH_SAME | RESP_CHKN & PASS->PON", [r for r in rows if r["case"]["stratum"] == "CHICKEN_SH_SAME" and r["case"]["is_resp_chicken_pon"] and not r["case"]["orig_is_pon"]]),
        ("CHICKEN_SH_SAME | eff>=0 & PASS->PON", [r for r in rows if r["case"]["stratum"] == "CHICKEN_SH_SAME" and r["case"]["eff_delta"] >= 0 and not r["case"]["orig_is_pon"]]),
        ("CHICKEN_SH_SAME | eff<0 & PASS->PON", [r for r in rows if r["case"]["stratum"] == "CHICKEN_SH_SAME" and r["case"]["eff_delta"] < 0 and not r["case"]["orig_is_pon"]]),
        ("SAME_EFF_GAIN>=4 | champ=PASS (flip->PON)", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_GAIN>=4" and not r["case"]["orig_is_pon"]]),
        ("SAME_EFF_GAIN>=4 | champ=PON (flip->PASS)", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_GAIN>=4" and r["case"]["orig_is_pon"]]),
        ("SAME_EFF_GAIN_1_3 | champ=PASS (flip->PON)", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_GAIN_1_3" and not r["case"]["orig_is_pon"]]),
        ("SAME_EFF_GAIN_1_3 | champ=PON (flip->PASS)", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_GAIN_1_3" and r["case"]["orig_is_pon"]]),
        ("SAME_EFF_ZERO | champ=PASS (flip->PON)", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_ZERO" and not r["case"]["orig_is_pon"]]),
        ("SAME_EFF_ZERO | champ=PON (flip->PASS)", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_ZERO" and r["case"]["orig_is_pon"]]),
        ("SAME_EFF_LOSS_1_3 | champ=PASS (flip->PON)", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_LOSS_1_3" and not r["case"]["orig_is_pon"]]),
        ("SAME_EFF_LOSS_1_3 | champ=PON (flip->PASS)", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_LOSS_1_3" and r["case"]["orig_is_pon"]]),
        ("SAME_EFF_LOSS<=-4 | champ=PASS (flip->PON)", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_LOSS<=-4" and not r["case"]["orig_is_pon"]]),
        ("SAME_EFF_LOSS<=-4 | champ=PON (flip->PASS)", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_LOSS<=-4" and r["case"]["orig_is_pon"]]),
        ("SAME_SH=0 | champ=PON (flip->PASS)", [r for r in rows if r["case"]["sh_delta"] == 0 and r["case"]["pre_sh"] == 0 and r["case"]["orig_is_pon"]]),
        ("SAME_SH=0 | champ=PASS (flip->PON)", [r for r in rows if r["case"]["sh_delta"] == 0 and r["case"]["pre_sh"] == 0 and not r["case"]["orig_is_pon"]]),
        ("SAME_SH=1 | EFF_GAIN>=4 & PASS->PON", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_GAIN>=4" and r["case"]["pre_sh"] == 1 and not r["case"]["orig_is_pon"]]),
        ("SAME_SH=2 | EFF_GAIN>=4 & PASS->PON", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_GAIN>=4" and r["case"]["pre_sh"] == 2 and not r["case"]["orig_is_pon"]]),
        ("SAME_SH | breaks_7p & PON->PASS", [r for r in rows if r["case"]["sh_delta"] == 0 and r["case"]["breaks_7p"] and r["case"]["orig_is_pon"]]),
        ("SAME_SH | big_improve(ddz/fl) & PASS->PON", [r for r in rows if r["case"]["sh_delta"] == 0 and r["case"]["big_delta"] < 0 and not r["case"]["orig_is_pon"]]),
        ("IMPROVE_PASS (all PASS->PON)", [r for r in rows if r["case"]["stratum"] == "IMPROVE_PASS"]),
        ("IMPROVE_PASS | chicken PASS->PON", [r for r in rows if r["case"]["stratum"] == "IMPROVE_PASS" and r["case"]["is_fixed_chicken"]]),
        ("IMPROVE_PASS | non-7p PASS->PON", [r for r in rows if r["case"]["stratum"] == "IMPROVE_PASS" and not r["case"]["breaks_7p"]]),
        ("IMPROVE_PASS | breaks_7p PASS->PON", [r for r in rows if r["case"]["stratum"] == "IMPROVE_PASS" and r["case"]["breaks_7p"]]),
        ("IMPROVE_PON_GRAY (all PON->PASS)", [r for r in rows if r["case"]["stratum"] == "IMPROVE_PON_GRAY"]),
        ("IMPROVE_PON_GRAY | breaks_7p PON->PASS", [r for r in rows if r["case"]["stratum"] == "IMPROVE_PON_GRAY" and r["case"]["breaks_7p"]]),
    ]

    # Table 2: Pure Mahjong Laws (PON - PASS)
    law_slices = [
        ("CHICKEN_SH_SAME (all)", [r for r in rows if r["case"]["stratum"] == "CHICKEN_SH_SAME"]),
        ("CHICKEN_SH_SAME | RESP_CHKN", [r for r in rows if r["case"]["stratum"] == "CHICKEN_SH_SAME" and r["case"]["is_resp_chicken_pon"]]),
        ("CHICKEN_SH_SAME | sh=0", [r for r in rows if r["case"]["stratum"] == "CHICKEN_SH_SAME" and r["case"]["pre_sh"] == 0]),
        ("CHICKEN_SH_SAME | sh>=1", [r for r in rows if r["case"]["stratum"] == "CHICKEN_SH_SAME" and r["case"]["pre_sh"] >= 1]),
        ("SAME_EFF_GAIN>=4", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_GAIN>=4"]),
        ("SAME_EFF_GAIN_1_3", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_GAIN_1_3"]),
        ("SAME_EFF_ZERO", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_ZERO"]),
        ("SAME_EFF_LOSS_1_3", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_LOSS_1_3"]),
        ("SAME_EFF_LOSS<=-4", [r for r in rows if r["case"]["stratum"] == "SAME_EFF_LOSS<=-4"]),
        ("SAME_SH=0 (non-chicken)", [r for r in rows if r["case"]["sh_delta"] == 0 and not r["case"]["is_fixed_chicken"] and r["case"]["pre_sh"] == 0]),
        ("SAME_SH=1 (non-chicken)", [r for r in rows if r["case"]["sh_delta"] == 0 and not r["case"]["is_fixed_chicken"] and r["case"]["pre_sh"] == 1]),
        ("SAME_SH>=2 (non-chicken)", [r for r in rows if r["case"]["sh_delta"] == 0 and not r["case"]["is_fixed_chicken"] and r["case"]["pre_sh"] >= 2]),
    ]

    summary = {
        "model": model_path,
        "model_sha256": model_sha,
        "total_games": total_games,
        "replayed_roots": len(rows),
        "strata_pool_counts": pools,
        "flip_slices": {},
        "law_slices": {},
    }

    lines = [
        "# Counterfactual Pon Gray-Zone Replay Summary",
        "",
        f"- Model: `{model_path}` (`{model_sha[:12]}`)",
        f"- Replayed roots: `{len(rows)}` × `{n_rep}` shuffled suffixes (`{len(rows)*2*n_rep:,}` branch rollouts)",
        f"- Population pools in `{total_games}` games: `{json.dumps(pools)}`",
        "",
        "## 1. Flip Champion Decision (`alt - orig`)",
        "",
        "| Slice | n | ΔEV ± SE | z | PopOcc/sr | PopEV/sr | Win% (orig→alt) | Jiao% (orig→alt) | FP% (orig→alt) | ΔHu | ΔChkn | ΔResp | ΔBean | ΔCJ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, sub in flip_slices:
        st = agg(sub, mode="flip")
        if st is None:
            continue
        summary["flip_slices"][name] = st
        c = st["cats"]
        lines.append(
            f"| `{name}` | {st['n']} | `{st['mean']:+.3f} ± {st['se']:.3f}` | {st['z']:+.1f} | "
            f"{st['pop_occ_per_sr']:.4f} | `{st['pop_ev_per_sr']:+.4f}` | "
            f"{st['won'][0]:.1f}%→{st['won'][1]:.1f}% | {st['jiao'][0]:.1f}%→{st['jiao'][1]:.1f}% | "
            f"{st['fp'][0]:.1f}%→{st['fp'][1]:.1f}% | "
            f"{c[0]:+.2f} | {c[1]:+.2f} | {c[2]:+.2f} | {c[3]:+.2f} | {c[4]:+.2f} |"
        )

    lines += [
        "",
        "## 2. Pure Pon Laws (`PON - PASS`)",
        "",
        "| Slice | n | ΔEV ± SE (`PON - PASS`) | z | Win% (PASS→PON) | Jiao% (PASS→PON) | FP% (PASS→PON) | ΔHu | ΔChkn | ΔResp | ΔBean | ΔCJ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, sub in law_slices:
        st = agg(sub, mode="pon_vs_pass")
        if st is None:
            continue
        summary["law_slices"][name] = st
        c = st["cats"]
        lines.append(
            f"| `{name}` | {st['n']} | `{st['mean']:+.3f} ± {st['se']:.3f}` | {st['z']:+.1f} | "
            f"{st['won'][0]:.1f}%→{st['won'][1]:.1f}% | {st['jiao'][0]:.1f}%→{st['jiao'][1]:.1f}% | "
            f"{st['fp'][0]:.1f}%→{st['fp'][1]:.1f}% | "
            f"{c[0]:+.2f} | {c[1]:+.2f} | {c[2]:+.2f} | {c[3]:+.2f} | {c[4]:+.2f} |"
        )

    return summary, "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", default=str(Path(__file__).resolve().parents[1] / "python"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--games", type=int, default=6000)
    parser.add_argument("--seed-base", type=int, default=56000000)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--collect-batch", type=int, default=125)
    parser.add_argument("--replay-batch", type=int, default=16)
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
                    f"  collected {g_done}/{args.games} games ({g_done/dt:.1f} g/s, pon roots={len(cases_all):,})",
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
            "SAME_EFF_GAIN>=4": 1500,
            "SAME_EFF_GAIN_1_3": 1000,
            "SAME_EFF_ZERO": 1000,
            "SAME_EFF_LOSS_1_3": 1000,
            "SAME_EFF_LOSS<=-4": 1200,
            "CHICKEN_SH_SAME": 1100,
            "IMPROVE_PASS": 600,
            "IMPROVE_PON_GRAY": 600,
        }
        cases = _stratify(cases_all, quotas, seed=20261207)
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
