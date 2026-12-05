"""Zero-torch NumPy V4 decision tensorizer for lightweight CPU replay workers.

Produces bit-identical arrays to gymj.v4_features.tensorize_v4_decisions without
importing PyTorch in worker processes (avoiding Windows DLL pagefile exhaustion).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

import numpy as np


_MAX_TILE_COPIES = 4.0
_MAX_HAND_TILES = 14.0
_MAX_ROUTE_DRAW_KINDS = 27.0
_MAX_ROUTE_DRAW_COPIES = 108.0
_MAX_FLUSH_DRAW_KINDS = 9.0
_MAX_FLUSH_DRAW_COPIES = 36.0
_MAX_DISCARDS = 72.0
_MAX_MELDS = 4.0
_MAX_FIXED_CHICKENS = 8.0
_MAX_REFERENCE_FAN = 9.0
_MAX_REFERENCE_HU_POINTS = 45.0
_MAX_DECISION_SEQUENCE = 256.0
_TILE_TYPE_COUNT = 27
_PLAYER_COUNT = 4
_TILE_PAD = 27
_PLAYER_PAD = 4
_ACTION_TYPE_PAD = 10

_SHANTEN_LUT = {s: (8.0 - float(s)) / 9.0 for s in range(-1, 9)}
_TILE_BIT_SHIFTS = np.arange(_TILE_TYPE_COUNT, dtype=np.int64)


def load_runtime_no_torch(runtime_dir: Path | str):
    """Load frozen _gymj and KanHeuristicEvaluator without importing torch."""
    runtime_path = Path(runtime_dir).resolve()
    pkg_dir = runtime_path / "gymj"
    pyd_path, = pkg_dir.glob("*.pyd")

    # Install a lightweight namespace package stub for `gymj` so submodules
    # like `kan_teacher` can import `._gymj`, `.agent`, `.env`, `.teacher`
    # without executing `gymj/__init__.py` (which imports torch).
    pkg = types.ModuleType("gymj")
    pkg.__path__ = [str(pkg_dir)]
    pkg.__package__ = "gymj"
    sys.modules["gymj"] = pkg

    spec = importlib.util.spec_from_file_location("gymj._gymj", str(pyd_path))
    _gymj = importlib.util.module_from_spec(spec)
    sys.modules["gymj._gymj"] = _gymj
    spec.loader.exec_module(_gymj)

    from gymj.kan_teacher import KanHeuristicEvaluator

    if "torch" in sys.modules:
        raise RuntimeError("torch was unexpectedly imported in a CPU worker")

    pattern_bits = np.array([
        _gymj.PATTERN_STANDARD,
        _gymj.PATTERN_ALL_TRIPLETS,
        _gymj.PATTERN_SEVEN_PAIRS,
        _gymj.PATTERN_DRAGON_SEVEN_PAIRS,
        _gymj.PATTERN_DI_LONG,
        _gymj.PATTERN_FLUSH,
        _gymj.PATTERN_SINGLE_WAIT,
    ], dtype=np.int64)
    # Precompute 128-entry LUT for 7-bit pattern masks.
    pattern_lut = np.zeros((128, 7), dtype=np.float32)
    for m in range(128):
        for j, b in enumerate(pattern_bits):
            if m & int(b):
                pattern_lut[m, j] = 1.0

    action_type_indices = {
        _gymj.ActionType.PASS: 0,
        _gymj.ActionType.DISCARD: 1,
        _gymj.ActionType.PON: 2,
        _gymj.ActionType.ANKAN: 3,
        _gymj.ActionType.KAKAN: 4,
        _gymj.ActionType.DAIMINKAN: 5,
        _gymj.ActionType.TSUMO: 6,
        _gymj.ActionType.RON: 7,
        _gymj.ActionType.DECLARE_READY: 8,
        _gymj.ActionType.DRAW: 9,
    }
    action_family_indices = {
        _gymj.ActionFamily.TURN: 0,
        _gymj.ActionFamily.RESPONSE: 1,
        _gymj.ActionFamily.READY: 2,
        _gymj.ActionFamily.UNSUPPORTED: 3,
    }
    draw_kind_indices = {
        _gymj.DecisionDrawKind.NONE: 0,
        _gymj.DecisionDrawKind.OPENING: 1,
        _gymj.DecisionDrawKind.NORMAL: 2,
        _gymj.DecisionDrawKind.REPLACEMENT: 3,
    }
    meld_type_indices = {
        _gymj.MeldType.PON: 0,
        _gymj.MeldType.ANKAN: 1,
        _gymj.MeldType.KAKAN: 2,
        _gymj.MeldType.DAIMINKAN: 3,
    }
    phase_indices = {
        _gymj.RoundPhase.NOT_STARTED: 0,
        _gymj.RoundPhase.AWAIT_TURN_ACTION: 1,
        _gymj.RoundPhase.AWAIT_READY_DECLARATION: 2,
        _gymj.RoundPhase.AWAIT_DISCARD_RESPONSES: 3,
        _gymj.RoundPhase.AWAIT_KAKAN_RESPONSES: 4,
        _gymj.RoundPhase.REPLACEMENT_DRAW: 5,
        _gymj.RoundPhase.FINISHED: 6,
    }
    kan_types = (
        _gymj.ActionType.ANKAN,
        _gymj.ActionType.KAKAN,
        _gymj.ActionType.DAIMINKAN,
    )
    return types.SimpleNamespace(
        gymj=_gymj,
        kan_eval=KanHeuristicEvaluator(),
        pattern_bits=pattern_bits,
        pattern_lut=pattern_lut,
        action_type_indices=action_type_indices,
        action_family_indices=action_family_indices,
        draw_kind_indices=draw_kind_indices,
        meld_type_indices=meld_type_indices,
        phase_indices=phase_indices,
        kan_types=kan_types,
    )


def _pattern_bits_vec(mask: int, env) -> np.ndarray:
    if 0 <= mask < 128:
        return env.pattern_lut[mask]
    return ((mask & env.pattern_bits) != 0).astype(np.float32)


def _fill_hand(hand, concealed, visible, summary_out, tiles_out, env):
    summary_out[0] = float(hand.post_discard_state)
    routes = hand.routes
    r0, r1, r2 = routes[0], routes[1], routes[2]
    summary_out[1] = _SHANTEN_LUT[int(r0.shanten)]
    summary_out[2] = _SHANTEN_LUT[int(r1.shanten)]
    summary_out[3] = _SHANTEN_LUT[int(r2.shanten)]
    summary_out[4] = float(r0.effective_draws.kinds) / _MAX_ROUTE_DRAW_KINDS
    summary_out[5] = float(r1.effective_draws.kinds) / _MAX_ROUTE_DRAW_KINDS
    summary_out[6] = float(r2.effective_draws.kinds) / _MAX_ROUTE_DRAW_KINDS
    summary_out[7] = float(r0.effective_draws.copies) / _MAX_ROUTE_DRAW_COPIES
    summary_out[8] = float(r1.effective_draws.copies) / _MAX_ROUTE_DRAW_COPIES
    summary_out[9] = float(r2.effective_draws.copies) / _MAX_ROUTE_DRAW_COPIES

    flushes = hand.flushes
    cursor = 10
    for flush in flushes:
        summary_out[cursor] = _SHANTEN_LUT[int(flush.shanten)]
        summary_out[cursor + 1] = float(flush.concealed_tiles) / _MAX_HAND_TILES
        summary_out[cursor + 2] = float(flush.off_suit_tiles) / _MAX_HAND_TILES
        summary_out[cursor + 3] = float(flush.meld_compatible)
        summary_out[cursor + 4] = float(flush.effective_draws.kinds) / _MAX_FLUSH_DRAW_KINDS
        summary_out[cursor + 5] = float(flush.effective_draws.copies) / _MAX_FLUSH_DRAW_COPIES
        cursor += 6
    bfm = int(hand.best_flush_suit_mask)
    summary_out[28] = 1.0 if (bfm & 1) else 0.0
    summary_out[29] = 1.0 if (bfm & 2) else 0.0
    summary_out[30] = 1.0 if (bfm & 4) else 0.0
    summary_out[31] = float(hand.live_wait_kinds) / _MAX_ROUTE_DRAW_KINDS
    summary_out[32] = float(hand.live_wait_copies) / _MAX_ROUTE_DRAW_COPIES

    inv4 = np.float32(0.25)
    tiles_out[:, 0] = concealed * inv4
    tiles_out[:, 1] = visible * inv4
    tiles_out[:, 2] = (4.0 - visible) * inv4
    tiles_out[:, 3] = np.asarray(r0.effective_draws.remaining_by_tile, dtype=np.float32) * inv4
    tiles_out[:, 4] = np.asarray(r1.effective_draws.remaining_by_tile, dtype=np.float32) * inv4
    tiles_out[:, 5] = np.asarray(r2.effective_draws.remaining_by_tile, dtype=np.float32) * inv4
    tiles_out[:, 6] = np.asarray(flushes[0].effective_draws.remaining_by_tile, dtype=np.float32) * inv4
    tiles_out[:, 7] = np.asarray(flushes[1].effective_draws.remaining_by_tile, dtype=np.float32) * inv4
    tiles_out[:, 8] = np.asarray(flushes[2].effective_draws.remaining_by_tile, dtype=np.float32) * inv4

    swm = int(hand.shape_wait_mask)
    lwm = int(hand.live_wait_mask)
    if swm:
        tiles_out[:, 9] = ((swm >> _TILE_BIT_SHIFTS) & 1).astype(np.float32)
    if lwm:
        tiles_out[:, 10] = ((lwm >> _TILE_BIT_SHIFTS) & 1).astype(np.float32)
    if swm or lwm:
        wait_values = hand.wait_values
        for tile_id in range(_TILE_TYPE_COUNT):
            wait = wait_values[tile_id]
            pm = int(wait.pattern_mask)
            if pm:
                tiles_out[tile_id, 11:18] = _pattern_bits_vec(pm, env)
            if wait.base_fan:
                tiles_out[tile_id, 18] = float(wait.base_fan) / _MAX_REFERENCE_FAN
            if wait.base_hu_points:
                tiles_out[tile_id, 19] = float(wait.base_hu_points) / _MAX_REFERENCE_HU_POINTS
            if wait.remaining_copies:
                tiles_out[tile_id, 20] = float(wait.remaining_copies) * 0.25


def fill_v4_views(decisions, views: dict[str, np.ndarray], env) -> None:
    """Fill pre-allocated shared-memory views[:len(decisions)] bit-identically."""
    n = len(decisions)
    _gymj = env.gymj
    action_space = _gymj.ACTION_SPACE_SIZE
    max_discards = _gymj.MAX_DISCARD_EVENTS
    max_melds = _gymj.MAX_MELDS
    ready_none = _gymj.ReadyKind.NONE
    ready_tianting = _gymj.ReadyKind.TIAN_TING
    ready_baoting = _gymj.ReadyKind.BAO_TING
    pon_type = _gymj.ActionType.PON

    # Reset only the active [:n] prefix in place.
    views["hand_summary"][:n].fill(0.0)
    views["hand_tiles"][:n].fill(0.0)
    views["discard_tiles"][:n].fill(_TILE_PAD)
    views["discard_players"][:n].fill(_PLAYER_PAD)
    views["discard_called"][:n].fill(0.0)
    views["discard_valid"][:n].fill(False)
    views["meld_tiles"][:n].fill(_TILE_PAD)
    views["meld_owners"][:n].fill(_PLAYER_PAD)
    views["meld_sources"][:n].fill(_PLAYER_PAD)
    views["meld_types"][:n].fill(0)
    views["meld_valid"][:n].fill(False)
    views["player_tiles"][:n].fill(0.0)
    views["player_summary"][:n].fill(0.0)
    views["context"][:n].fill(0.0)
    views["phase"][:n].fill(0)
    views["current_actor"][:n].fill(_PLAYER_PAD)
    views["current_discard"][:n].fill(_TILE_PAD)
    views["current_discard_actor"][:n].fill(_PLAYER_PAD)
    views["dealer"][:n].fill(_PLAYER_PAD)
    views["ready_kinds"][:n].fill(0)
    views["current_waits"][:n].fill(0.0)
    views["locked_ready_waits"][:n].fill(0.0)
    views["progress"][:n].fill(0.0)
    views["last_draw_kind"][:n].fill(0)
    views["hot_discard_player"][:n].fill(_PLAYER_PAD)
    views["action_legal"][:n].fill(False)
    views["action_supported"][:n].fill(False)
    views["action_type"][:n].fill(_ACTION_TYPE_PAD)
    views["action_family"][:n].fill(3)
    views["action_tile"][:n].fill(_TILE_PAD)
    views["action_source"][:n].fill(_PLAYER_PAD)
    views["action_target"][:n].fill(_PLAYER_PAD)
    views["action_scalar"][:n].fill(0.0)
    views["action_ready_waits"][:n].fill(0.0)
    views["discard_post_hand_summary"][:n].fill(0.0)
    views["discard_post_hand_tiles"][:n].fill(0.0)
    views["pon_follow_up_mask"][:n].fill(False)
    views["pon_follow_up_summary"][:n].fill(0.0)
    views["pon_follow_up_tiles"][:n].fill(0.0)
    if "kan_adapter_features" in views:
        views["kan_adapter_features"][:n].fill(0.0)

    a_type_idx = env.action_type_indices
    a_fam_idx = env.action_family_indices
    draw_idx = env.draw_kind_indices
    meld_idx = env.meld_type_indices
    phase_idx = env.phase_indices
    kan_types = env.kan_types
    kan_eval = env.kan_eval

    for row, decision in enumerate(decisions):
        obs = decision.observation
        public = decision.public_state

        # Public player tiles & summaries
        pt = views["player_tiles"][row]
        ps = views["player_summary"][row]
        public_owned = np.zeros((4, _TILE_TYPE_COUNT), dtype=np.int16)
        river = np.zeros_like(public_owned)
        meld_cnt = np.zeros_like(public_owned)
        for pid, pl in enumerate(public.players):
            r_arr = np.asarray(pl.river_counts, dtype=np.int16)
            c_arr = np.asarray(pl.called_discard_counts, dtype=np.int16)
            m_arr = np.asarray(pl.meld_tile_counts, dtype=np.int16)
            po_arr = np.asarray(pl.public_owned_tile_counts, dtype=np.int16)
            river[pid] = r_arr
            meld_cnt[pid] = m_arr
            public_owned[pid] = po_arr
            pt[pid, :, 0] = r_arr * np.float32(0.25)
            pt[pid, :, 1] = c_arr * np.float32(0.25)
            pt[pid, :, 2] = m_arr * np.float32(0.25)
            pt[pid, :, 3] = po_arr * np.float32(0.25)
            mtc = pl.meld_type_counts
            btc = pl.bean_type_counts
            ps[pid, 0] = float(mtc[0]) / _MAX_MELDS
            ps[pid, 1] = float(mtc[1]) / _MAX_MELDS
            ps[pid, 2] = float(mtc[2]) / _MAX_MELDS
            ps[pid, 3] = float(mtc[3]) / _MAX_MELDS
            ps[pid, 4] = float(btc[0]) / _MAX_MELDS
            ps[pid, 5] = float(btc[1]) / _MAX_MELDS
            ps[pid, 6] = float(btc[2]) / _MAX_MELDS
            ps[pid, 7] = float(pl.discard_count) / _MAX_DISCARDS
            ps[pid, 8] = float(pl.meld_count) / _MAX_MELDS
            ps[pid, 9] = float(pl.fixed_chicken_count) / _MAX_FIXED_CHICKENS
            ps[pid, 10] = float(pl.known_tenpai_status)
            ps[pid, 11] = float(pl.signed_fixed_chicken_count) / _MAX_FIXED_CHICKENS
            ps[pid, 12] = float(pl.chongfeng_chicken_count)
            ps[pid, 13] = float(pl.responsibility_chicken_given_count)
            ps[pid, 14] = float(pl.responsibility_chicken_received_count) / 3.0

        concealed = (public_owned[0] - river[0] - meld_cnt[0]).astype(np.float32)
        visible = public_owned.sum(axis=0).astype(np.float32)
        _fill_hand(
            public.hand,
            concealed,
            visible,
            views["hand_summary"][row],
            views["hand_tiles"][row],
            env,
        )

        # Progress
        prog = decision.progress
        pr = views["progress"][row]
        pr[0] = float(prog.decision_sequence) / _MAX_DECISION_SEQUENCE
        pr[1:5] = prog.has_normal_drawn
        pr[5:9] = prog.has_discarded
        pr[9:13] = prog.opening_hand_changed
        pr[13:17] = prog.ready_window_closed
        pr[17] = float(prog.must_discard_after_call)
        pr[18] = float(prog.pending_discard_is_hot)
        pr[19] = float(prog.pending_kakan)
        views["last_draw_kind"][row] = draw_idx[prog.last_draw_kind]
        hp = int(prog.hot_discard_player)
        views["hot_discard_player"][row] = hp if 0 <= hp <= _PLAYER_PAD else _PLAYER_PAD

        # Discards
        dc = int(obs.discard_count)
        if dc:
            views["discard_valid"][row, :dc] = True
            discards = obs.discards
            dt = views["discard_tiles"][row]
            dp = views["discard_players"][row]
            dcal = views["discard_called"][row]
            for idx in range(dc):
                ev = discards[idx]
                dt[idx] = int(ev.tile)
                dp[idx] = int(ev.relative_actor)
                dcal[idx] = 1.0 if ev.was_called else 0.0

        # Melds
        mc = int(obs.meld_count)
        if mc:
            melds = obs.melds
            for idx in range(mc):
                m = melds[idx]
                if not m.valid:
                    continue
                views["meld_valid"][row, idx] = True
                views["meld_tiles"][row, idx] = int(m.tile)
                views["meld_owners"][row, idx] = int(m.relative_owner)
                views["meld_sources"][row, idx] = int(m.relative_source)
                views["meld_types"][row, idx] = meld_idx[m.type]

        # Context & scalar metadata
        sh = int(obs.shanten)
        if sh < -1:
            sh = -1
        elif sh > 8:
            sh = 8
        ctx = views["context"][row]
        ctx[0] = float(obs.wall_remaining) / 108.0
        ctx[1] = _SHANTEN_LUT[sh]
        ctx[2] = float(dc) / max_discards
        ctx[3] = float(mc) / max_melds

        views["phase"][row] = phase_idx[obs.phase]
        v = int(obs.current_actor)
        views["current_actor"][row] = v if 0 <= v < 4 else _PLAYER_PAD
        v = int(obs.current_discard)
        views["current_discard"][row] = v if 0 <= v < 27 else _TILE_PAD
        v = int(obs.current_discard_actor)
        views["current_discard_actor"][row] = v if 0 <= v < 4 else _PLAYER_PAD
        v = int(obs.dealer)
        views["dealer"][row] = v if 0 <= v < 4 else _PLAYER_PAD
        views["ready_kinds"][row] = obs.ready_kinds

        wm = int(obs.waits)
        if wm:
            views["current_waits"][row] = ((wm >> _TILE_BIT_SHIFTS) & 1).astype(np.float32)
        lwm = int(obs.locked_ready_waits)
        if lwm:
            views["locked_ready_waits"][row] = ((lwm >> _TILE_BIT_SHIFTS) & 1).astype(np.float32)

        # Actions
        actions = decision.actions
        has_legal_kan = False
        pon_tile = -1
        a_legal = views["action_legal"][row]
        a_supp = views["action_supported"][row]
        a_type = views["action_type"][row]
        a_fam = views["action_family"][row]
        a_tile = views["action_tile"][row]
        a_src = views["action_source"][row]
        a_tgt = views["action_target"][row]
        a_scal = views["action_scalar"][row]
        a_rwait = views["action_ready_waits"][row]
        d_sum = views["discard_post_hand_summary"][row]
        d_tiles = views["discard_post_hand_tiles"][row]

        for aid in range(action_space):
            cand = actions[aid]
            if not cand.legal:
                continue
            a_legal[aid] = True
            a_supp[aid] = bool(cand.supported_by_v4)
            sem = cand.semantics
            st = sem.type
            a_type[aid] = a_type_idx[st]
            a_fam[aid] = a_fam_idx[sem.family]
            tile = int(sem.tile)
            a_tile[aid] = tile if 0 <= tile < 27 else _TILE_PAD
            rs = int(sem.relative_source)
            a_src[aid] = rs if 0 <= rs < 4 else _PLAYER_PAD
            rt = int(sem.relative_target)
            a_tgt[aid] = rt if 0 <= rt < 4 else _PLAYER_PAD
            if st in kan_types:
                has_legal_kan = True
            elif st == pon_type:
                pon_tile = tile

            sc = a_scal[aid]
            sc[0] = float(cand.post_hand_known)
            hu = cand.hu
            if hu.available:
                sc[1] = 1.0
                sc[2] = float(hu.is_tsumo)
                sc[3] = float(hu.is_qianggang)
                sc[4:11] = _pattern_bits_vec(int(hu.pattern_mask), env)
                sc[11] = float(hu.shape_fan) / _MAX_REFERENCE_FAN
                sc[12] = float(hu.ready_fan) / _MAX_REFERENCE_FAN
                sc[13] = float(hu.timing_fan) / _MAX_REFERENCE_FAN
                sc[14] = float(hu.special_fan) / _MAX_REFERENCE_FAN
                sc[15] = float(hu.total_fan) / _MAX_REFERENCE_FAN
                sc[16] = float(hu.hu_points) / _MAX_REFERENCE_HU_POINTS
            ready = cand.ready
            if ready.available:
                sc[17] = 1.0
                rk = ready.kind
                sc[18] = 1.0 if rk == ready_none else 0.0
                sc[19] = 1.0 if rk == ready_tianting else 0.0
                sc[20] = 1.0 if rk == ready_baoting else 0.0
                sc[21] = float(ready.wait_kinds) / _MAX_ROUTE_DRAW_KINDS
                sc[22] = float(ready.wait_copies) / _MAX_ROUTE_DRAW_COPIES
                sc[23] = float(ready.max_base_hu_points) / _MAX_REFERENCE_HU_POINTS
                rwm = int(ready.wait_mask)
                if rwm:
                    a_rwait[aid] = ((rwm >> _TILE_BIT_SHIFTS) & 1).astype(np.float32)
            pf = cand.pass_features
            if pf.available:
                sc[24] = 1.0
                sc[25] = float(pf.declines_pon)
                sc[26] = float(pf.declines_daiminkan)
                sc[27] = float(pf.declines_ron)
                sc[28] = float(pf.declines_ready)

            if cand.post_hand_known:
                concealed[tile] -= 1.0
                _fill_hand(cand.post_hand, concealed, visible, d_sum[tile], d_tiles[tile], env)
                concealed[tile] += 1.0

        follow = decision.pon_follow_up
        if follow.available:
            after_pon = concealed.copy()
            after_pon[pon_tile] -= 2.0
            p_mask = views["pon_follow_up_mask"][row]
            p_sum = views["pon_follow_up_summary"][row]
            p_tiles = views["pon_follow_up_tiles"][row]
            f_hands = follow.post_discard_hands
            for did, is_legal in enumerate(follow.discard_mask):
                if not is_legal:
                    continue
                after_pon[did] -= 1.0
                _fill_hand(f_hands[did], after_pon, visible, p_sum[did], p_tiles[did], env)
                after_pon[did] += 1.0
                p_mask[did] = True

        if has_legal_kan and "kan_adapter_features" in views:
            legal_mask = tuple(1 if actions[aid].legal else 0 for aid in range(action_space))
            _, evals = kan_eval.evaluate_best_shanten_baseline(obs, legal_mask)
            kf = views["kan_adapter_features"][row]
            for ev in evals:
                kf[ev.action_id, 0] = 1.0
                kf[ev.action_id, 1] = (8.0 - float(ev.baseline_shanten)) / 9.0
                kf[ev.action_id, 2] = (8.0 - float(ev.expected_shanten_after_kan)) / 9.0
                kf[ev.action_id, 3] = float(ev.improve_probability)
                kf[ev.action_id, 4] = float(ev.same_probability)
                kf[ev.action_id, 5] = float(ev.worse_probability)
                kf[ev.action_id, 6] = float(ev.expected_shanten_delta) / 9.0
