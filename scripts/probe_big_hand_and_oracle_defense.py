"""Fast GPU-batched fixed-wall ceiling probes for TWO major strategic ideas on top of pon-v1 (4CD8AE94):

Probe A — Idea 2 (Opponent-Wait Prediction Defense):
  Gives Candidate 100% PERFECT GOD-MODE ORACLE access to opponents' exact legal Ron tiles
  to measure the UNBEATABLE theoretical upper bound of ANY wait-prediction network:
    - A1_ORACLE_ZERO_COST : dodge real Ron only if sh<=orig_sh & eff>=orig_eff (& lw>=orig_lw at sh=0)
    - A2_ORACLE_SAME_SH   : dodge real Ron at sh<=orig_sh (any eff_loss, never fold)
    - A3_ORACLE_DODGE_ALL : dodge EVERY real Ron (allow sh_cost>0 if no same-sh safe tile exists)
    - A4_ORACLE_SMART_FOLD: dodge same-sh; only fold if orig_sh>=1 OR opp Ron is big hand (>=10pts) / hot

Probe B — Idea 1 (Multi-Step Coherent Big-Hand Pursuit: Flush 清一色 & Seven Pairs 七对/龙七对):
  First audits natural embryo frequencies in pon-v1, then runs coherent multi-step fixed-wall tests:
    - B1_FLUSH_ZERO_SH    : pursue Flush when flush_sh == min_sh (0 shanten sacrifice) & meld_compatible
    - B2_FLUSH_1SH_EARLY  : pursue Flush allowing 1 shanten sacrifice when flush_sh<=2 & wall>=24 (abort late)
    - B3_SEVEN_PAIRS      : pursue Seven Pairs / Dragon 7P when self_melds==0 & 7p_sh<=min_sh (& 7p_sh<=2)

Uses the exact 6-seat-pair fixed-wall rotation and wall-cluster bootstrap CI from evaluate_v4_fast_gpu.py.
"""
from __future__ import annotations

import argparse
from collections import Counter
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
SEAT_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261207
_FIXED_CHICKENS = (16, 18)
_PON = 81
_TSUMO = 83
_RON = 84
_PASS = 85


def _bind_runtime(runtime_dir: Path | str) -> None:
    for p in (str(_SCRIPTS_DIR), str(Path(runtime_dir).resolve())):
        if p not in sys.path:
            sys.path.insert(0, p)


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


def _build_schedule(games: int, seed_start: int) -> list[tuple[int, int, int, tuple[int, int]]]:
    out = []
    for i in range(games):
        wall_idx = i // 6
        pair = SEAT_PAIRS[i % 6]
        seed = seed_start + wall_idx
        dealer = wall_idx % 4
        out.append((wall_idx, seed, dealer, pair))
    return out


def _hand_sh_eff_lw(hand):
    routes = list(hand.routes)
    min_sh = min(int(r.shanten) for r in routes)
    rows = [r.effective_draws.remaining_by_tile for r in routes if int(r.shanten) == min_sh]
    eff = int(sum(max(vals) for vals in zip(*rows))) if rows else 0
    lw = int(hand.live_wait_copies)
    return min_sh, eff, lw


def _exact_opp_ron_info(arena, self_p: int, feat, gymj) -> tuple[int, int]:
    """Return (ron_mask_27, big_ron_mask_27) of tiles that will ACTUALLY deal into an opponent right now."""
    ObsEnc = gymj.ObservationEncoder
    PrivPat = gymj.PrivilegedPatternEncoder

    # Fast pre-check: if NO opponent is tenpai, skip PrivilegedPatternEncoder completely!
    opp_waits = []
    for rel in (1, 2, 3):
        opp_id = (self_p + rel) % 4
        wmask = int(ObsEnc.encode(arena, opp_id).waits)
        if wmask != 0:
            opp_waits.append((rel, wmask))
    if not opp_waits:
        return 0, 0

    pp = PrivPat.encode(arena, self_p)
    try:
        is_hot = (int(pp.progress.hot_discard_player) == 0)
    except Exception:
        is_hot = False

    ron_mask = 0
    big_ron_mask = 0
    players = feat.public_state.players  # relative: 0=self, 1..3=opp
    for rel, wmask in opp_waits:
        pl = players[rel]
        opp_ready = int(feat.observation.ready_kinds[rel]) != 0 or bool(pl.known_tenpai_status)
        opp_bean = sum(int(x) for x in pl.bean_type_counts) > 0
        has_passport = is_hot or opp_ready or opp_bean

        wvals = pp.player_patterns[rel].wait_values
        for t in range(27):
            if not ((wmask >> t) & 1):
                continue
            pts = int(wvals[t].base_hu_points)
            if has_passport or pts >= 10:
                ron_mask |= (1 << t)
                if pts >= 10 or is_hot or opp_ready:
                    big_ron_mask |= (1 << t)
    return ron_mask, big_ron_mask


def _apply_probe_override(mode: str, arena, p: int, ids: list[int], feat, logits: np.ndarray, gymj) -> tuple[int, bool]:
    base_choice = int(np.argmax(logits))
    if mode == "BASE":
        return base_choice, False
    if _TSUMO in ids or _RON in ids:
        return base_choice, False

    # === PROBE A: ORACLE DEFENSE MODES ===
    if mode.startswith("A"):
        if not (0 <= base_choice < 27):
            return base_choice, False
        legal_d = [a for a in ids if 0 <= a < 27]
        if len(legal_d) < 2:
            return base_choice, False
        ron_mask, big_ron_mask = _exact_opp_ron_info(arena, p, feat, gymj)
        if not ((ron_mask >> base_choice) & 1):
            return base_choice, False  # base_choice does NOT deal in -> zero drift!

        safe_d = [t for t in legal_d if not ((ron_mask >> t) & 1)]
        if not safe_d:
            return base_choice, False  # all legal discards deal in

        orig_sh, orig_eff, orig_lw = _hand_sh_eff_lw(feat.actions[base_choice].post_hand)
        safe_info = [(t, *_hand_sh_eff_lw(feat.actions[t].post_hand)) for t in safe_d]

        if mode == "A1_ORACLE_ZERO_COST":
            cands = [
                t for t, sh, eff, lw in safe_info
                if sh <= orig_sh and eff >= orig_eff and (orig_sh > 0 or lw >= orig_lw)
                and (t not in _FIXED_CHICKENS)
            ]
            if not cands:
                return base_choice, False
            return max(cands, key=lambda t: float(logits[t])), True

        same_sh = [t for t, sh, _, _ in safe_info if sh <= orig_sh]
        if same_sh:
            return max(same_sh, key=lambda t: float(logits[t])), True

        if mode == "A2_ORACLE_SAME_SH":
            return base_choice, False

        if mode == "A3_ORACLE_DODGE_ALL":
            min_safe_sh = min(sh for _, sh, _, _ in safe_info)
            best_fold = [t for t, sh, _, _ in safe_info if sh == min_safe_sh]
            return max(best_fold, key=lambda t: float(logits[t])), True

        if mode == "A4_ORACLE_SMART_FOLD":
            is_big_danger = bool((big_ron_mask >> base_choice) & 1)
            if orig_sh >= 1 or is_big_danger:
                min_safe_sh = min(sh for _, sh, _, _ in safe_info)
                best_fold = [t for t, sh, _, _ in safe_info if sh == min_safe_sh]
                return max(best_fold, key=lambda t: float(logits[t])), True
            return base_choice, False

    # === PROBE B: MULTI-STEP COHERENT BIG-HAND MODES ===
    if mode in ("B1_FLUSH_ZERO_SH", "B2_FLUSH_1SH_EARLY"):
        allow_1sh = (mode == "B2_FLUSH_1SH_EARLY")
        wall_rem = int(feat.observation.wall_remaining)

        # Case 1: Discard decision
        if 0 <= base_choice < 27:
            legal_d = [a for a in ids if 0 <= a < 27]
            if len(legal_d) < 2:
                return base_choice, False
            # Evaluate each post-discard hand
            best_min_sh = 99
            d_info = []
            for t in legal_d:
                h = feat.actions[t].post_hand
                sh, eff, lw = _hand_sh_eff_lw(h)
                if sh < best_min_sh:
                    best_min_sh = sh
                # Best meld-compatible flush
                fl_best_sh, fl_best_eff, fl_best_suit = 99, 0, -1
                for s_idx, fl in enumerate(h.flushes):
                    if not fl.meld_compatible:
                        continue
                    fsh = int(fl.shanten)
                    feff = int(sum(fl.effective_draws.remaining_by_tile))
                    if fsh < fl_best_sh or (fsh == fl_best_sh and feff > fl_best_eff):
                        fl_best_sh, fl_best_eff, fl_best_suit = fsh, feff, s_idx
                d_info.append((t, sh, eff, lw, fl_best_sh, fl_best_eff, fl_best_suit))

            min_fl_sh = min(x[4] for x in d_info)
            if min_fl_sh > 2:
                return base_choice, False
            # Check commitment threshold
            if min_fl_sh <= best_min_sh:
                committed = True
            elif allow_1sh and (min_fl_sh == best_min_sh + 1) and wall_rem >= 24:
                committed = True
            else:
                committed = False
            if not committed:
                return base_choice, False

            # Pick best flush-preserving discard (avoid tossing fixed chickens if alternatives exist)
            fl_cands = [x for x in d_info if x[4] == min_fl_sh]
            non_chkn = [x for x in fl_cands if x[0] not in _FIXED_CHICKENS]
            pool = non_chkn if non_chkn else fl_cands
            # Prefer highest flush_eff, then lowest overall sh, then highest base logit
            chosen = max(pool, key=lambda x: (x[5], -x[1], float(logits[x[0]])))[0]
            return chosen, (chosen != base_choice)

        # Case 2: Pon vs Pass decision
        if _PON in ids and _PASS in ids and base_choice in (_PON, _PASS) and feat.pon_follow_up.available:
            h_pre = feat.public_state.hand
            pre_sh = min(int(r.shanten) for r in h_pre.routes)
            fl_compat = [(s_idx, int(fl.shanten)) for s_idx, fl in enumerate(h_pre.flushes) if fl.meld_compatible]
            if not fl_compat:
                return base_choice, False
            best_s, pre_fl_sh = min(fl_compat, key=lambda kv: kv[1])
            if pre_fl_sh > 2:
                return base_choice, False
            committed = (pre_fl_sh <= pre_sh) or (allow_1sh and pre_fl_sh == pre_sh + 1 and wall_rem >= 24)
            if not committed:
                return base_choice, False

            pon_tile = int(feat.actions[_PON].semantics.tile)
            pon_suit = pon_tile // 9
            if pon_suit != best_s:
                # Suppress off-suit Pon that would destroy meld-compatible Flush (except 1->0 into tenpai or fixed chicken)
                if base_choice == _PON and (pon_tile not in _FIXED_CHICKENS):
                    post_sh = min(
                        min(int(r.shanten) for r in feat.pon_follow_up.post_discard_hands[t].routes)
                        for t, ok in enumerate(feat.pon_follow_up.discard_mask) if ok
                    )
                    if post_sh >= 1:
                        return _PASS, True
            else:
                # In-suit Pon: encourage if it improves flush shanten!
                if base_choice == _PASS:
                    post_fl_sh = min(
                        int(feat.pon_follow_up.post_discard_hands[t].flushes[best_s].shanten)
                        for t, ok in enumerate(feat.pon_follow_up.discard_mask) if ok
                    )
                    if post_fl_sh < pre_fl_sh:
                        return _PON, True
        return base_choice, False

    if mode == "B3_SEVEN_PAIRS":
        self_melds = int(feat.public_state.players[0].meld_count)
        if self_melds > 0:
            return base_choice, False
        wall_rem = int(feat.observation.wall_remaining)

        if 0 <= base_choice < 27:
            legal_d = [a for a in ids if 0 <= a < 27]
            if len(legal_d) < 2:
                return base_choice, False
            best_min_sh = 99
            d_info = []
            for t in legal_d:
                h = feat.actions[t].post_hand
                sh, eff, lw = _hand_sh_eff_lw(h)
                if sh < best_min_sh:
                    best_min_sh = sh
                sp_route = h.routes[2]
                sp_sh = int(sp_route.shanten)
                sp_eff = int(sum(sp_route.effective_draws.remaining_by_tile))
                d_info.append((t, sh, eff, lw, sp_sh, sp_eff))
            min_sp_sh = min(x[4] for x in d_info)
            if not (min_sp_sh <= 2 and (min_sp_sh <= best_min_sh or (min_sp_sh == 1 and best_min_sh == 2 and wall_rem >= 20))):
                return base_choice, False
            sp_cands = [x for x in d_info if x[4] == min_sp_sh]
            non_chkn = [x for x in sp_cands if x[0] not in _FIXED_CHICKENS]
            pool = non_chkn if non_chkn else sp_cands
            chosen = max(pool, key=lambda x: (x[5], -x[1], float(logits[x[0]])))[0]
            return chosen, (chosen != base_choice)

        if _PON in ids and _PASS in ids and base_choice == _PON and feat.pon_follow_up.available:
            h_pre = feat.public_state.hand
            pre_sh = min(int(r.shanten) for r in h_pre.routes)
            pre_sp_sh = int(h_pre.routes[2].shanten)
            pon_tile = int(feat.actions[_PON].semantics.tile)
            if (pon_tile not in _FIXED_CHICKENS) and pre_sp_sh <= 1 and pre_sp_sh <= pre_sh:
                return _PASS, True
        return base_choice, False

    return base_choice, False


def _play_batch_worker(batch_items, mode: str, env, eval_features):
    gymj = env.gymj
    ActionEncoder = gymj.ActionEncoder
    DecisionFeatureEncoder = gymj.DecisionFeatureEncoder

    games = []
    for wall_idx, seed, dealer, pair in batch_items:
        ar = gymj.Arena(seed=seed, dealer=dealer)
        ar.start_round()
        games.append({
            "wall_idx": wall_idx,
            "pair": set(pair),
            "arena": ar,
            "overrides": 0,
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
                    ar.submit_action(enc.action_at(ids[0]))
                else:
                    feat = DecisionFeatureEncoder.encode(ar, p)
                    pending.append((g, p, enc, ids, feat))
                    next_active.append(g)
                    break
        if pending:
            all_logits = eval_features([row[4] for row in pending])
            for (g, p, enc, ids, feat), logits in zip(pending, all_logits):
                if p in g["pair"]:
                    choice, did_ov = _apply_probe_override(mode, g["arena"], p, ids, feat, logits, gymj)
                    if did_ov:
                        g["overrides"] += 1
                else:
                    choice = int(np.argmax(logits))
                assert enc.is_legal(choice)
                g["arena"].submit_action(enc.action_at(choice))
        active = next_active

    results = []
    for g in games:
        ar = g["arena"]
        pair = g["pair"]
        deltas = [int(x) for x in ar.round_settlement.ledger.score_deltas]
        cand_sum = sum(deltas[s] for s in pair)

        cats = [0, 0, 0, 0, 0]
        for t in ar.round_settlement.ledger.transfers:
            c = t.category.name
            idx = 0 if c == "HU" else 1 if c == "CHICKEN" else 2 if c == "RESPONSIBILITY_CHICKEN" else 3 if "BEAN" in c else 4 if c == "CHA_JIAO" else -1
            if idx < 0:
                continue
            pts = int(t.points)
            if t.to_player in pair:
                cats[idx] += pts
            if t.from_player in pair:
                cats[idx] -= pts

        res = ar.result
        cand_hu = base_hu = cand_fp = base_fp = 0
        cand_big = base_big = cand_fl = base_fl = cand_7p = base_7p = 0
        if res.reason.name == "RON":
            fp = int(res.fangpao_player)
            if fp in pair:
                cand_fp += 1
            else:
                base_fp += 1
        for hd in ar.round_settlement.hu_settlements:
            wp = int(hd.player_id)
            items = {it.type.name for it in hd.score.items}
            is_big = any(x != "PING_HU" for x in items)
            is_fl = ("QING_YI_SE" in items) or ("QING_DAN_DIAO" in items)
            is_7p = ("QI_DUI" in items) or ("LONG_QI_DUI" in items) or ("DI_LONG" in items)
            if wp in pair:
                cand_hu += 1
                cand_big += int(is_big)
                cand_fl += int(is_fl)
                cand_7p += int(is_7p)
            else:
                base_hu += 1
                base_big += int(is_big)
                base_fl += int(is_fl)
                base_7p += int(is_7p)

        results.append({
            "wall_idx": g["wall_idx"],
            "cand_sum": cand_sum,
            "cats": cats,
            "cand_hu": cand_hu,
            "base_hu": base_hu,
            "cand_fp": cand_fp,
            "base_fp": base_fp,
            "cand_big": cand_big,
            "base_big": base_big,
            "cand_fl": cand_fl,
            "base_fl": base_fl,
            "cand_7p": cand_7p,
            "base_7p": base_7p,
            "overrides": g["overrides"],
        })
    return results


def _worker_proc(wid, runtime_dir, shm_name, specs, req_queue, resp_conn):
    for p in (str(_SCRIPTS_DIR), str(Path(runtime_dir).resolve())):
        if p not in sys.path:
            sys.path.insert(0, p)
    import fast_v4_numpy as fvn

    env = fvn.load_runtime_no_torch(runtime_dir)
    shm = shared_memory.SharedMemory(name=shm_name)
    views = _shm_views(shm.buf, specs)

    def eval_features(feats):
        n = len(feats)
        max_b = next(iter(views.values())).shape[0]
        if n <= max_b:
            fvn.fill_v4_views(feats, views, env)
            req_queue.put(("infer", wid, n))
            return resp_conn.recv()
        out = None
        pos = 0
        while pos < n:
            chunk = feats[pos : pos + max_b]
            k = len(chunk)
            fvn.fill_v4_views(chunk, views, env)
            req_queue.put(("infer", wid, k))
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
            mode, batch_items = payload
            res = _play_batch_worker(batch_items, mode, env, eval_features)
            req_queue.put(("done", wid, res))
    except BaseException:
        import traceback
        req_queue.put(("error", wid, traceback.format_exc()))
        raise
    finally:
        req_queue.put(("exit", wid, 0))
        shm.close()


def _summarize_mode(mode: str, results: list[dict], dt: float) -> dict:
    n_games = len(results)
    n_seats = 2 * n_games
    wall_map = {}
    for r in results:
        w = r["wall_idx"]
        s, c = wall_map.get(w, (0.0, 0))
        wall_map[w] = (s + r["cand_sum"], c + 2)
    wall_sums = np.array([v[0] for v in wall_map.values()], dtype=np.float64)
    wall_seats = np.array([v[1] for v in wall_map.values()], dtype=np.float64)
    mean = float(wall_sums.sum() / wall_seats.sum())
    n_walls = len(wall_sums)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, n_walls, size=(BOOTSTRAP_RESAMPLES, n_walls))
    boot = wall_sums[idx].sum(axis=1) / wall_seats[idx].sum(axis=1)
    ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    se = float(boot.std(ddof=1))
    z = mean / se if se > 1e-12 else 0.0
    p_one = 0.5 * math.erfc(z / math.sqrt(2.0))

    cats = [sum(r["cats"][k] for r in results) for k in range(5)]
    cand_hu = sum(r["cand_hu"] for r in results)
    base_hu = sum(r["base_hu"] for r in results)
    cand_fp = sum(r["cand_fp"] for r in results)
    base_fp = sum(r["base_fp"] for r in results)
    cand_big = sum(r["cand_big"] for r in results)
    base_big = sum(r["base_big"] for r in results)
    cand_fl = sum(r["cand_fl"] for r in results)
    base_fl = sum(r["base_fl"] for r in results)
    cand_7p = sum(r["cand_7p"] for r in results)
    base_7p = sum(r["base_7p"] for r in results)
    tot_ov = sum(r["overrides"] for r in results)

    return {
        "mode": mode,
        "games": n_games,
        "walls": n_walls,
        "seconds": round(dt, 1),
        "mean": mean,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "se": se,
        "z": z,
        "p_one": p_one,
        "ov_per_sr": tot_ov / n_seats,
        "cats": cats,
        "cand_hu": cand_hu,
        "base_hu": base_hu,
        "cand_fp": cand_fp,
        "base_fp": base_fp,
        "cand_big": cand_big,
        "base_big": base_big,
        "cand_fl": cand_fl,
        "base_fl": base_fl,
        "cand_7p": cand_7p,
        "base_7p": base_7p,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", default=str(Path(__file__).resolve().parents[1] / "python"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--games", type=int, default=3000)
    parser.add_argument("--seed-start", type=int, default=940000001)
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

    torch.set_num_threads(2)
    model_path = Path(args.model)
    model_sha = _sha256_file(model_path)
    actor = V4Agent.from_checkpoint(str(model_path), device="cuda", greedy=True).actor.eval()

    probe = Arena(seed=1, dealer=0)
    probe.start_round()
    sample_batch = tensorize_v4_decisions([DecisionFeatureEncoder.encode(probe, int(probe.current_decision().player))])
    max_batch = max(args.batch_games * 2, 256)
    specs, shm_size = _build_shm_layout(sample_batch, max_batch)

    modes = [
        "A1_ORACLE_ZERO_COST",
        "A2_ORACLE_SAME_SH",
        "A3_ORACLE_DODGE_ALL",
        "A4_ORACLE_SMART_FOLD",
        "B1_FLUSH_ZERO_SH",
        "B2_FLUSH_1SH_EARLY",
        "B3_SEVEN_PAIRS",
    ]
    schedule = _build_schedule(args.games, args.seed_start)
    batches_base = [schedule[i : i + args.batch_games] for i in range(0, len(schedule), args.batch_games)]

    ctx = mp.get_context("spawn")
    req_queue = ctx.Queue()
    shms, views_by_worker, send_conns, procs = [], [], [], []
    all_summaries = []

    try:
        for wid in range(args.workers):
            shm = shared_memory.SharedMemory(create=True, size=shm_size)
            shms.append(shm)
            views_by_worker.append(_shm_views(shm.buf, specs))
            recv_conn, send_conn = ctx.Pipe(duplex=False)
            send_conns.append(send_conn)
            proc = ctx.Process(target=_worker_proc, args=(wid, str(args.runtime), shm.name, specs, req_queue, recv_conn))
            proc.start()
            recv_conn.close()
            procs.append(proc)

        for mode in modes:
            t0 = time.perf_counter()
            print(f"\n=== Running {mode} ({args.games} fixed-wall games vs pon-v1 {model_sha[:12]}) ===", flush=True)
            mode_batches = [(mode, b) for b in batches_base]
            b_iter = iter(mode_batches)
            in_flight = 0
            for wid in range(args.workers):
                nxt = next(b_iter, None)
                if nxt is not None:
                    send_conns[wid].send(nxt)
                    in_flight += 1

            mode_results = []
            while in_flight > 0:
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
                            mode_results.extend(m2[2])
                            in_flight -= 1
                            nxt = next(b_iter, None)
                            if nxt is not None:
                                send_conns[m2[1]].send(nxt)
                                in_flight += 1
                        elif m2[0] == "error":
                            raise RuntimeError(f"worker {m2[1]} failed:\n{m2[2]}")

                    if len(pending) == 1:
                        w0, n0 = pending[0]
                        vw = views_by_worker[w0]
                        tb = V4TensorBatch(**{k: torch.from_numpy(vw[k][:n0]).to("cuda", non_blocking=True) for k, _, _, _ in specs})
                        with torch.inference_mode():
                            logits = actor(tb).cpu().numpy()
                        send_conns[w0].send(logits)
                    else:
                        tb = V4TensorBatch(**{
                            k: torch.from_numpy(np.concatenate([views_by_worker[w][k][:n] for w, n in pending], axis=0)).to("cuda", non_blocking=True)
                            for k, _, _, _ in specs
                        })
                        with torch.inference_mode():
                            logits = actor(tb).cpu().numpy()
                        off = 0
                        for w, n in pending:
                            send_conns[w].send(logits[off : off + n])
                            off += n
                elif kind == "done":
                    mode_results.extend(payload)
                    in_flight -= 1
                    nxt = next(b_iter, None)
                    if nxt is not None:
                        send_conns[wid].send(nxt)
                        in_flight += 1
                elif kind == "error":
                    raise RuntimeError(f"worker {wid} failed:\n{payload}")

            dt = time.perf_counter() - t0
            st = _summarize_mode(mode, mode_results, dt)
            all_summaries.append(st)
            print(
                f"  DONE {mode} in {dt:.1f}s ({args.games/dt:.1f} g/s) | "
                f"dEV={st['mean']:+.4f} [{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}] (SE={st['se']:.4f}, z={st['z']:+.2f}) | "
                f"ov={st['ov_per_sr']:.3f}/sr | HU {st['cand_hu']} vs {st['base_hu']} | FP {st['cand_fp']} vs {st['base_fp']} | "
                f"FL {st['cand_fl']} vs {st['base_fl']} | 7P {st['cand_7p']} vs {st['base_7p']} | "
                f"cats(H/C/R/B/J)={st['cats']}",
                flush=True,
            )

        for wid in range(args.workers):
            send_conns[wid].send(None)
    finally:
        for sc in send_conns:
            try:
                sc.close()
            except Exception:
                pass
        for proc in procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
        for shm in shms:
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass

    lines = [
        "# Probe A (Oracle Defense Ceiling) & Probe B (Multi-Step Big-Hand Ceiling)",
        "",
        f"- Base Model: `{model_path}` (`{model_sha[:12]}`)",
        f"- Games per mode: `{args.games}` fixed-wall games (`{args.games // 6}` unique walls, `{2 * args.games}` seat-rounds/side)",
        "",
        "| Mode | ΔEV/sr | 95% CI | SE | z | Ov/sr | Hu (C vs B) | FP (C vs B) | Flush (C vs B) | 7P (C vs B) | ΔHu / ΔChkn / ΔResp / ΔBean / ΔCJ |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for st in all_summaries:
        c = st["cats"]
        lines.append(
            f"| `{st['mode']}` | **`{st['mean']:+.4f}`** | `[{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}]` | {st['se']:.4f} | **{st['z']:+.2f}** | "
            f"{st['ov_per_sr']:.3f} | {st['cand_hu']} vs {st['base_hu']} | {st['cand_fp']} vs {st['base_fp']} | "
            f"{st['cand_fl']} vs {st['base_fl']} | {st['cand_7p']} vs {st['base_7p']} | "
            f"{c[0]:+d} / {c[1]:+d} / {c[2]:+d} / {c[3]:+d} / {c[4]:+d} |"
        )
    md = "\n".join(lines) + "\n"
    (out_dir / "probe_summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    (out_dir / "probe_summary.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
