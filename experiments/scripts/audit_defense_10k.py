"""10,000-game fast selfplay deal-in & defense audit for the current champion model.

Uses 1 GPU inference server in main process + N pure-CPU workers (zero torch in workers)
via fast_v4_numpy + SharedMemory to finish 10,000 games in ~90-100 seconds.

Outputs a comprehensive breakdown of:
1. Overall round outcomes (Tsumo / Ron / Hot Cannon / Qianggang / Exhaustive Draw)
2. Exact Ron causes (hot cannon, ready/bao-ting, bean, flush, all-triplets, 7-pairs, shabao)
3. Public risk-bucket matrix across ALL multi-choice discards:
   - opportunity frequency (total & per seat-round)
   - deal-in rate (%)
   - avg HU loss & avg total net score on deal-in
   - raw deal-in damage per seat-round (ceiling indicator)
   - how often the champion threw a risky/live tile while holding a safer same-shanten or fold tile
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


def _extract_discard_audit(feat, player_id: int, legal_d: list[int], choice: int) -> dict:
    """Compute purely-public threat & safety descriptors for a multi-choice discard."""
    obs = feat.observation
    pub = feat.public_state
    prog = feat.progress

    wall_rem = int(obs.wall_remaining)
    is_hot = bool(prog.pending_discard_is_hot)
    ready_kinds = obs.ready_kinds  # length 4
    vis_counts = obs.visible_counts  # length 27 (public visible count, excludes self concealed)

    # Recent 4 discards (chronological)
    dc = int(obs.discard_count)
    recent_tiles = set()
    if dc > 0:
        start = max(0, dc - 4)
        for i in range(start, dc):
            recent_tiles.add(int(obs.discards[i].tile))

    # Public table visible count (excluding self concealed hand)
    hand_counts = obs.hand_counts
    table_vis = [max(0, int(vis_counts[t]) - int(hand_counts[t])) for t in range(27)]

    # Both public_state.players and obs.ready_kinds are relative-seat indexed: 0=self, 1..3=opponents
    opp_ready = 0
    opp_bean = 0
    opp_meld2 = 0
    opp_meld3 = 0
    opp_flush2_suits = 0  # bitmask of suits (1<<0 wan, 1<<1 tong, 1<<2 tiao)
    opp_flush1_suits = 0
    threat_rivers = []  # river_counts of threatening opponents (ready, bean, or meld>=2)
    ready_rivers = []
    all_opp_rivers = []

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

        # Check single-suit meld flush pressure
        if q_melds >= 1:
            mt = qp.meld_tile_counts
            suit_has = [
                any(int(mt[s * 9 + r]) > 0 for r in range(9))
                for s in range(3)
            ]
            if sum(suit_has) == 1:
                s_idx = suit_has.index(True)
                if q_melds >= 2:
                    opp_flush2_suits |= (1 << s_idx)
                elif int(qp.discard_count) >= 4:
                    # Also check how many tiles of s_idx they discarded in river
                    rc = qp.river_counts
                    s_river = sum(int(rc[s_idx * 9 + r]) for r in range(9))
                    if s_river <= 1:
                        opp_flush1_suits |= (1 << s_idx)

        rc = qp.river_counts
        all_opp_rivers.append(rc)
        if q_ready:
            ready_rivers.append(rc)
        if q_ready or q_beans > 0 or q_melds >= 2:
            threat_rivers.append(rc)

    # Self exhaustive-draw liability (public fixed/chongfeng chickens + kans)
    sp = pub.players[0]
    self_liability = (
        int(sp.fixed_chicken_count)
        + int(sp.chongfeng_chicken_count)
        + sum(int(x) for x in sp.bean_type_counts)
    )

    # Post-discard shanten for each legal discard
    sh_map = {}
    for t in legal_d:
        sh_map[t] = min(int(r.shanten) for r in feat.actions[t].post_hand.routes)
    self_min_sh = min(sh_map.values())
    chosen_sh = sh_map[choice]

    # Simple transparent public danger score per tile (higher = more dangerous)
    def tile_safety(t: int):
        v = table_vis[t]
        suit = t // 9
        rank = t % 9  # 0..8
        in_f2 = bool(opp_flush2_suits & (1 << suit))
        in_f1 = bool(opp_flush1_suits & (1 << suit))
        genb_all_threat = (
            len(threat_rivers) > 0 and all(int(rc[t]) > 0 for rc in threat_rivers)
        )
        genb_any_threat = any(int(rc[t]) > 0 for rc in threat_rivers)
        genb_ready = (
            len(ready_rivers) > 0 and all(int(rc[t]) > 0 for rc in ready_rivers)
        )
        rec_pass = t in recent_tiles
        is_mid = 2 <= rank <= 6
        is_term = rank in (0, 8)
        # Heuristic danger score (used purely for audit bucketing / alternative availability)
        d = 0.0
        if v == 0:
            d += 3.0
        elif v == 1:
            d += 1.5
        elif v == 2:
            d += 0.5
        else:
            d += 0.0  # visible >= 3 (dead/last copy)
        if is_mid:
            d += 1.0
        elif not is_term:
            d += 0.5
        if in_f2:
            d += 4.0
        elif in_f1:
            d += 1.5
        if genb_all_threat:
            d -= 3.5
        elif genb_any_threat:
            d -= 1.0
        if rec_pass:
            d -= 1.5
        return d, v, in_f2, in_f1, genb_all_threat, genb_ready, rec_pass, is_mid

    c_d, c_v, c_f2, c_f1, c_genb, c_genb_r, c_rec, c_mid = tile_safety(choice)
    c_risky = c_f2 or (c_v == 0 and not c_genb and not c_rec)
    c_very_safe = (not c_f2) and (c_genb or c_v >= 2 or c_rec)

    same_sh_dangers = []
    fold_dangers = []
    has_safe_same_sh = False
    has_safe_fold = False
    for t in legal_d:
        if t == choice:
            continue
        td, tv, tf2, tf1, tgenb, tgenbr, trec, tmid = tile_safety(t)
        t_safe = (not tf2) and (tgenb or tv >= 2 or trec)
        if sh_map[t] == chosen_sh:
            same_sh_dangers.append((td, t))
            if t_safe and (td <= c_d - 1.5):
                has_safe_same_sh = True
        elif sh_map[t] > chosen_sh:
            fold_dangers.append((td, t))
            if t_safe and (td <= c_d - 1.5):
                has_safe_fold = True

    min_d_same_sh = min((x[0] for x in same_sh_dangers), default=c_d)
    min_d_all = min([c_d] + [x[0] for x in same_sh_dangers] + [x[0] for x in fold_dangers])

    return {
        "player": player_id,
        "choice": choice,
        "wall_rem": wall_rem,
        "is_hot": is_hot,
        "opp_ready": opp_ready,
        "opp_bean": opp_bean,
        "opp_meld2": opp_meld2,
        "opp_meld3": opp_meld3,
        "opp_flush2": opp_flush2_suits != 0,
        "opp_flush1": opp_flush1_suits != 0,
        "self_min_sh": self_min_sh,
        "chosen_sh": chosen_sh,
        "self_liability": self_liability,
        "c_vis": c_v,
        "c_in_f2": c_f2,
        "c_in_f1": c_f1,
        "c_genb": c_genb,
        "c_genb_r": c_genb_r,
        "c_rec": c_rec,
        "c_mid": c_mid,
        "c_risky": c_risky,
        "c_very_safe": c_very_safe,
        "c_danger": c_d,
        "danger_gap_same_sh": max(0.0, c_d - min_d_same_sh),
        "danger_gap_any": max(0.0, c_d - min_d_all),
        "has_safe_same_sh": has_safe_same_sh,
        "has_safe_fold": has_safe_fold,
        "n_legal_d": len(legal_d),
    }


def _bucket_keys(m: dict) -> list[str]:
    """Return all audit bucket tags that apply to a multi-choice discard record."""
    tags = ["ALL_DISCARDS"]
    wall = m["wall_rem"]
    sh = m["self_min_sh"]

    # Primary threat buckets
    if m["is_hot"]:
        tags.append("THREAT_HOT_CANNON")
        if m["c_risky"]:
            tags.append("THREAT_HOT_CANNON|RISKY_TILE")
    if m["opp_ready"] > 0:
        tags.append("THREAT_OPP_READY")
        if m["c_risky"]:
            tags.append("THREAT_OPP_READY|RISKY_TILE")
        if sh >= 2:
            tags.append("THREAT_OPP_READY|SELF_SH>=2")
        elif sh == 1:
            tags.append("THREAT_OPP_READY|SELF_SH=1")
        else:
            tags.append("THREAT_OPP_READY|SELF_SH=0")
    if m["opp_bean"] > 0:
        tags.append("THREAT_OPP_BEAN")
        if wall <= 24:
            tags.append("THREAT_OPP_BEAN|WALL<=24")
        if wall <= 24 and m["c_risky"]:
            tags.append("THREAT_OPP_BEAN|WALL<=24|RISKY")
        if wall <= 24 and sh >= 2:
            tags.append("THREAT_OPP_BEAN|WALL<=24|SH>=2")
    if m["opp_meld2"] > 0:
        tags.append("THREAT_OPP_MELD>=2")
        if m["opp_meld3"] > 0:
            tags.append("THREAT_OPP_MELD>=3")
        if wall <= 24:
            tags.append("THREAT_OPP_MELD>=2|WALL<=24")
        if m["c_risky"] and wall <= 24:
            tags.append("THREAT_OPP_MELD>=2|WALL<=24|RISKY")
    if m["opp_flush2"]:
        tags.append("THREAT_OPP_FLUSH2")
        if m["c_in_f2"]:
            tags.append("THREAT_OPP_FLUSH2|MATCH_SUIT")
            if m["c_vis"] == 0:
                tags.append("THREAT_OPP_FLUSH2|MATCH_SUIT|LIVE0")
            if sh >= 1:
                tags.append("THREAT_OPP_FLUSH2|MATCH_SUIT|SH>=1")
        else:
            tags.append("THREAT_OPP_FLUSH2|OFF_SUIT")

    any_threat = m["is_hot"] or m["opp_ready"] > 0 or m["opp_bean"] > 0 or m["opp_meld2"] > 0
    if any_threat:
        tags.append("ANY_THREAT")
        if m["c_risky"]:
            tags.append("ANY_THREAT|RISKY_TILE")
            if m["has_safe_same_sh"]:
                tags.append("ANY_THREAT|RISKY|HAS_SAFE_SAME_SH")
            if m["has_safe_fold"]:
                tags.append("ANY_THREAT|RISKY|HAS_SAFE_FOLD")
        if wall <= 20:
            tags.append("ANY_THREAT|WALL<=20")
            if sh >= 2:
                tags.append("ANY_THREAT|WALL<=20|SH>=2")
                if m["c_risky"]:
                    tags.append("ANY_THREAT|WALL<=20|SH>=2|RISKY")
                if m["self_liability"] == 0:
                    tags.append("ANY_THREAT|WALL<=20|SH>=2|LIAB=0")
                else:
                    tags.append("ANY_THREAT|WALL<=20|SH>=2|LIAB>=1")
            elif sh == 1:
                tags.append("ANY_THREAT|WALL<=20|SH=1")
            else:
                tags.append("ANY_THREAT|WALL<=20|SH=0")
    else:
        tags.append("NO_PUBLIC_THREAT")
        if wall <= 16:
            tags.append("NO_PUBLIC_THREAT|WALL<=16")

    # Wall & shanten breakdown
    if wall <= 12:
        tags.append("WALL<=12")
        if sh >= 2:
            tags.append("WALL<=12|SH>=2")
    elif wall <= 24:
        tags.append("WALL_13..24")
        if sh >= 2:
            tags.append("WALL_13..24|SH>=2")
    elif wall <= 36:
        tags.append("WALL_25..36")
    else:
        tags.append("WALL>36")

    # Tile visibility breakdown (under ANY_THREAT)
    if any_threat:
        tags.append(f"ANY_THREAT|VIS={min(m['c_vis'], 3)}")
        if m["c_genb"]:
            tags.append("ANY_THREAT|GENBUTSU")
        if m["c_rec"]:
            tags.append("ANY_THREAT|RECENT_PASS")

    return tags


def _empty_bucket():
    # [n_discards, n_dealt_in, sum_hu_loss, sum_total_loss, n_has_safe_same_sh, n_has_safe_fold,
    #  n_dealt_has_safe_same_sh, n_dealt_has_safe_fold]
    return [0, 0, 0.0, 0.0, 0, 0, 0, 0]


def _run_worker_batch(seeds: list[int], env, eval_features):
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
            "last_discard_meta": None,  # (is_multi_choice, meta_dict_or_None)
            "discards": [],  # list of meta dicts for all multi-choice discards
        })

    buckets = defaultdict(_empty_bucket)
    outcomes = Counter()
    ron_causes = Counter()
    ron_cause_losses = defaultdict(lambda: [0, 0.0, 0.0])  # [n, hu_loss, total_loss]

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
                        # Single legal discard (e.g. locked ready player -> shabao risk)
                        g["last_discard_meta"] = (False, {"player": p, "choice": choice})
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
                if 0 <= choice < 27:
                    legal_d = [aid for aid in ids if 0 <= aid < 27]
                    if len(legal_d) >= 2 and 83 not in ids and 84 not in ids:
                        meta = _extract_discard_audit(feat, p, legal_d, choice)
                        g["discards"].append(meta)
                        g["last_discard_meta"] = (True, meta)
                    else:
                        g["last_discard_meta"] = (False, {"player": p, "choice": choice})
                g["arena"].submit_action(enc.action_at(choice))

        active = next_active

    # Tally finished games
    total_ron_hu_loss = 0.0
    total_ron_net_loss = 0.0
    total_rons = 0
    total_multi_rons = 0
    total_locked_rons = 0

    for g in games:
        ar = g["arena"]
        res = ar.result
        reason = res.reason.name
        outcomes[reason] += 1

        dealt_meta = None
        hu_loss = 0.0
        net_loss = 0.0
        if reason == "RON" and int(res.fangpao_player) < 4:
            fp = int(res.fangpao_player)
            total_rons += 1
            # Sum HU points paid by fp
            for hs in ar.round_settlement.hu_settlements:
                hu_loss += float(hs.score.hu_points)
            net_loss = -float(ar.round_settlement.ledger.score_deltas[fp])
            total_ron_hu_loss += hu_loss
            total_ron_net_loss += net_loss

            # Classify why Ron happened (from winner settlement features + public state)
            is_multi, last_m = g["last_discard_meta"] or (False, None)
            if is_multi and last_m is not None and last_m["player"] == fp:
                total_multi_rons += 1
                dealt_meta = last_m
            else:
                total_locked_rons += 1

            # Winner cause tags (for the primary/all winners)
            cause_tags = set()
            if res.is_hot_cannon:
                cause_tags.add("HOT_CANNON")
            if not is_multi:
                cause_tags.add("LOCKED_READY_DISCARDER(SHABAO)")
            for hs in ar.round_settlement.hu_settlements:
                hf = hs.features
                if hf.ready_kind.name != "NONE":
                    cause_tags.add("WINNER_READY_" + hf.ready_kind.name)
                if hf.is_flush:
                    cause_tags.add("WINNER_FLUSH")
                pname = hf.pattern.name
                if pname != "STANDARD":
                    cause_tags.add("WINNER_" + pname)
                if hf.special.name != "NONE":
                    cause_tags.add("WINNER_SPECIAL_" + hf.special.name)
                if hf.timing.name != "NONE":
                    cause_tags.add("WINNER_TIMING_" + hf.timing.name)
            # Check if any winner had bean or public threat
            if dealt_meta is not None:
                if dealt_meta["opp_bean"] > 0:
                    cause_tags.add("PUBLIC_OPP_HAD_BEAN")
                if dealt_meta["opp_ready"] > 0:
                    cause_tags.add("PUBLIC_OPP_HAD_READY")
                if dealt_meta["opp_meld2"] > 0:
                    cause_tags.add("PUBLIC_OPP_HAD_MELD>=2")
                if dealt_meta["opp_flush2"]:
                    cause_tags.add("PUBLIC_OPP_HAD_FLUSH2")
                if (
                    not dealt_meta["is_hot"]
                    and dealt_meta["opp_bean"] == 0
                    and dealt_meta["opp_ready"] == 0
                    and dealt_meta["opp_meld2"] == 0
                ):
                    cause_tags.add("STEALTH_CONCEALED_NO_PUBLIC_THREAT")
            for ct in cause_tags:
                ron_causes[ct] += 1
                st = ron_cause_losses[ct]
                st[0] += 1
                st[1] += hu_loss
                st[2] += net_loss

        # Accumulate every multi-choice discard into its buckets
        for m in g["discards"]:
            is_deal = (m is dealt_meta)
            for tag in _bucket_keys(m):
                b = buckets[tag]
                b[0] += 1
                if m["has_safe_same_sh"]:
                    b[4] += 1
                if m["has_safe_fold"]:
                    b[5] += 1
                if is_deal:
                    b[1] += 1
                    b[2] += hu_loss
                    b[3] += net_loss
                    if m["has_safe_same_sh"]:
                        b[6] += 1
                    if m["has_safe_fold"]:
                        b[7] += 1

    return {
        "n_games": len(games),
        "outcomes": dict(outcomes),
        "total_rons": total_rons,
        "total_multi_rons": total_multi_rons,
        "total_locked_rons": total_locked_rons,
        "total_ron_hu_loss": total_ron_hu_loss,
        "total_ron_net_loss": total_ron_net_loss,
        "ron_causes": dict(ron_causes),
        "ron_cause_losses": {k: list(v) for k, v in ron_cause_losses.items()},
        "buckets": {k: list(v) for k, v in buckets.items()},
    }


def _worker_main(
    wid: int,
    runtime_dir: str,
    shm_name: str,
    specs: list,
    max_batch: int,
    req_q,
    resp_q,
    task_q,
    res_q,
):
    scripts_str = str(_SCRIPTS_DIR)
    if scripts_str not in sys.path:
        sys.path.insert(0, scripts_str)
    import fast_v4_numpy as fvn

    env = fvn.load_runtime_no_torch(runtime_dir)
    shm = shared_memory.SharedMemory(name=shm_name)
    views = _shm_views(shm.buf, specs)

    def eval_features(feats):
        n = len(feats)
        out = None
        pos = 0
        while pos < n:
            chunk = feats[pos : pos + max_batch]
            k = len(chunk)
            fvn.fill_v4_views(chunk, views, env)
            req_q.put((wid, k))
            logits_chunk = resp_q.get()
            if out is None:
                out = np.empty((n, logits_chunk.shape[1]), dtype=np.float32)
            out[pos : pos + k] = logits_chunk
            pos += k
        return out

    try:
        while True:
            seeds = task_q.get()
            if seeds is None:
                break
            res_q.put(_run_worker_batch(seeds, env, eval_features))
    except Exception as exc:
        import traceback
        res_q.put(("ERROR", wid, traceback.format_exc()))
    finally:
        shm.close()


def _format_report(agg: dict, model_path: str, model_sha: str, elapsed: float) -> str:
    n_games = agg["n_games"]
    n_seats = n_games * 4
    lines = [
        "# 10,000-Game Defense & Deal-In Audit",
        "",
        f"- Model: `{model_path}`",
        f"- SHA256: `{model_sha}`",
        f"- Games: `{n_games}` (`{n_seats}` seat-rounds), elapsed `{elapsed:.1f}s` (`{n_games/elapsed:.1f} games/s`)",
        "",
        "## 1. Round Outcomes",
        "",
        "| Reason | Games | % of Games |",
        "|---|---:|---:|",
    ]
    for k, v in sorted(agg["outcomes"].items(), key=lambda x: -x[1]):
        lines.append(f"| `{k}` | {v} | {100.0 * v / n_games:.2f}% |")

    tr = agg["total_rons"]
    tmr = agg["total_multi_rons"]
    tlr = agg["total_locked_rons"]
    avg_hu = agg["total_ron_hu_loss"] / max(tr, 1)
    avg_net = agg["total_ron_net_loss"] / max(tr, 1)
    lines += [
        "",
        f"- Total RONs: `{tr}` (`{100.0*tr/n_seats:.2f}%` per seat-round) — Multi-choice discarder: `{tmr}` (`{100.0*tmr/max(tr,1):.1f}%`), Locked-ready discarder (Shabao): `{tlr}` (`{100.0*tlr/max(tr,1):.1f}%`)",
        f"- Avg discarder loss per RON: HU `{avg_hu:.2f}` pts, Total round net `{avg_net:.2f}` pts",
        f"- Total RON damage per seat-round: HU `-{agg['total_ron_hu_loss']/n_seats:.3f}` pts, Net `-{agg['total_ron_net_loss']/n_seats:.3f}` pts",
        "",
        "## 2. Ron Cause Breakdown (non-exclusive tags across all RON rounds)",
        "",
        "| Cause Tag | Count | % of RONs | Avg HU Loss | Avg Net Loss | Total Net / Seat-Round |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tag, st in sorted(agg["ron_cause_losses"].items(), key=lambda x: -x[1][0]):
        cnt, hu_l, net_l = st
        lines.append(
            f"| `{tag}` | {cnt} | {100.0*cnt/max(tr,1):.1f}% | {hu_l/max(cnt,1):.2f} | {net_l/max(cnt,1):.2f} | -{net_l/n_seats:.3f} |"
        )

    lines += [
        "",
        "## 3. Public Risk-Bucket Matrix (Multi-Choice Discards Only)",
        "",
        "| Bucket | Discards | Opps/Seat | Deal-ins | Deal-in% | Avg HU Loss | Avg Net Loss | Net Damage/Seat | SafeSameSh% (All / Deal-in) | SafeFold% (All / Deal-in) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    ordered = [
        "ALL_DISCARDS",
        "NO_PUBLIC_THREAT",
        "NO_PUBLIC_THREAT|WALL<=16",
        "ANY_THREAT",
        "ANY_THREAT|RISKY_TILE",
        "ANY_THREAT|RISKY|HAS_SAFE_SAME_SH",
        "ANY_THREAT|RISKY|HAS_SAFE_FOLD",
        "THREAT_HOT_CANNON",
        "THREAT_HOT_CANNON|RISKY_TILE",
        "THREAT_OPP_READY",
        "THREAT_OPP_READY|RISKY_TILE",
        "THREAT_OPP_READY|SELF_SH=0",
        "THREAT_OPP_READY|SELF_SH=1",
        "THREAT_OPP_READY|SELF_SH>=2",
        "THREAT_OPP_BEAN",
        "THREAT_OPP_BEAN|WALL<=24",
        "THREAT_OPP_BEAN|WALL<=24|RISKY",
        "THREAT_OPP_BEAN|WALL<=24|SH>=2",
        "THREAT_OPP_MELD>=2",
        "THREAT_OPP_MELD>=3",
        "THREAT_OPP_MELD>=2|WALL<=24",
        "THREAT_OPP_MELD>=2|WALL<=24|RISKY",
        "THREAT_OPP_FLUSH2",
        "THREAT_OPP_FLUSH2|MATCH_SUIT",
        "THREAT_OPP_FLUSH2|MATCH_SUIT|LIVE0",
        "THREAT_OPP_FLUSH2|MATCH_SUIT|SH>=1",
        "THREAT_OPP_FLUSH2|OFF_SUIT",
        "ANY_THREAT|WALL<=20",
        "ANY_THREAT|WALL<=20|SH=0",
        "ANY_THREAT|WALL<=20|SH=1",
        "ANY_THREAT|WALL<=20|SH>=2",
        "ANY_THREAT|WALL<=20|SH>=2|RISKY",
        "ANY_THREAT|WALL<=20|SH>=2|LIAB=0",
        "ANY_THREAT|WALL<=20|SH>=2|LIAB>=1",
        "ANY_THREAT|VIS=0",
        "ANY_THREAT|VIS=1",
        "ANY_THREAT|VIS=2",
        "ANY_THREAT|VIS=3",
        "ANY_THREAT|GENBUTSU",
        "ANY_THREAT|RECENT_PASS",
        "WALL<=12",
        "WALL<=12|SH>=2",
        "WALL_13..24",
        "WALL_13..24|SH>=2",
        "WALL_25..36",
        "WALL>36",
    ]
    for tag in ordered:
        b = agg["buckets"].get(tag)
        if not b or b[0] == 0:
            continue
        nd, ndi, hu_l, net_l, ss_all, sf_all, ss_di, sf_di = b
        lines.append(
            f"| `{tag}` | {nd:,} | {nd/n_seats:.2f} | {ndi:,} | {100.0*ndi/nd:.2f}% | "
            f"{hu_l/max(ndi,1):.2f} | {net_l/max(ndi,1):.2f} | -{net_l/n_seats:.3f} | "
            f"{100.0*ss_all/nd:.1f}% / {100.0*ss_di/max(ndi,1):.1f}% | "
            f"{100.0*sf_all/nd:.1f}% / {100.0*sf_di/max(ndi,1):.1f}% |"
        )

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", default=str(Path(__file__).resolve().parents[2] / "python"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--games", type=int, default=10000)
    parser.add_argument("--seed-base", type=int, default=77000000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--games-per-batch", type=int, default=125)
    parser.add_argument("--device", default="cuda")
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
    device = args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    agent = V4Agent.from_checkpoint(str(model_path), device=device, greedy=True)
    actor = agent.actor.eval()
    print(f"Loaded model {model_path.name} ({model_sha[:12]}) on {device}", flush=True)
    print(
        f"Adapters: kan={actor.kan_adapter is not None}, "
        f"discard={actor.discard_adapter is not None}, "
        f"chongfeng={actor.chongfeng_adapter is not None}",
        flush=True,
    )

    # Probe sample batch layout
    ar0 = Arena(seed=1, dealer=0)
    ar0.start_round()
    f0 = DecisionFeatureEncoder.encode(ar0, int(ar0.current_decision().player))
    sample_batch = tensorize_v4_decisions([f0])
    max_batch = max(args.games_per_batch * 2, 256)
    specs, shm_bytes = _build_shm_layout(sample_batch, max_batch)
    field_names = [s[0] for s in specs]

    ctx = mp.get_context("spawn")
    req_q = ctx.Queue()
    res_q = ctx.Queue()
    task_q = ctx.Queue()
    resp_qs = [ctx.Queue() for _ in range(args.workers)]
    shms = [shared_memory.SharedMemory(create=True, size=shm_bytes) for _ in range(args.workers)]
    views_main = [_shm_views(s.buf, specs) for s in shms]

    procs = []
    for wid in range(args.workers):
        p = ctx.Process(
            target=_worker_main,
            args=(wid, args.runtime, shms[wid].name, specs, max_batch, req_q, resp_qs[wid], task_q, res_q),
        )
        p.start()
        procs.append(p)

    # Enqueue seed batches
    all_seeds = [args.seed_base + i for i in range(args.games)]
    batches = [
        all_seeds[i : i + args.games_per_batch]
        for i in range(0, len(all_seeds), args.games_per_batch)
    ]
    for b in batches:
        task_q.put(b)
    for _ in range(args.workers):
        task_q.put(None)

    from gymj.v4_features import V4TensorBatch

    agg = {
        "n_games": 0,
        "outcomes": Counter(),
        "total_rons": 0,
        "total_multi_rons": 0,
        "total_locked_rons": 0,
        "total_ron_hu_loss": 0.0,
        "total_ron_net_loss": 0.0,
        "ron_causes": Counter(),
        "ron_cause_losses": defaultdict(lambda: [0, 0.0, 0.0]),
        "buckets": defaultdict(_empty_bucket),
    }

    done_batches = 0
    total_batches = len(batches)
    try:
        while done_batches < total_batches:
            # Drain any completed worker batch results
            while not res_q.empty():
                item = res_q.get_nowait()
                if isinstance(item, tuple) and item[0] == "ERROR":
                    raise RuntimeError(f"Worker {item[1]} failed:\n{item[2]}")
                agg["n_games"] += item["n_games"]
                agg["outcomes"].update(item["outcomes"])
                agg["total_rons"] += item["total_rons"]
                agg["total_multi_rons"] += item["total_multi_rons"]
                agg["total_locked_rons"] += item["total_locked_rons"]
                agg["total_ron_hu_loss"] += item["total_ron_hu_loss"]
                agg["total_ron_net_loss"] += item["total_ron_net_loss"]
                agg["ron_causes"].update(item["ron_causes"])
                for k, v in item["ron_cause_losses"].items():
                    st = agg["ron_cause_losses"][k]
                    st[0] += v[0]
                    st[1] += v[1]
                    st[2] += v[2]
                for k, v in item["buckets"].items():
                    b = agg["buckets"][k]
                    for j in range(len(b)):
                        b[j] += v[j]
                done_batches += 1
                if done_batches % 16 == 0 or done_batches == total_batches:
                    dt = time.perf_counter() - t0
                    print(
                        f"  progress: {agg['n_games']}/{args.games} games ({agg['n_games']/dt:.1f} g/s, RONs={agg['total_rons']})",
                        flush=True,
                    )

            if done_batches >= total_batches:
                break

            # Collect GPU inference requests (coalesce up to workers)
            reqs = []
            try:
                reqs.append(req_q.get(timeout=0.02))
            except Exception:
                continue
            while len(reqs) < args.workers:
                try:
                    reqs.append(req_q.get_nowait())
                except Exception:
                    break

            # Merge all worker chunks into a single GPU forward pass
            slices = []
            total_k = 0
            for wid, k in reqs:
                slices.append((wid, total_k, total_k + k))
                total_k += k

            merged = {}
            for name in field_names:
                if len(reqs) == 1:
                    wid, k = reqs[0]
                    t = torch.from_numpy(views_main[wid][name][:k])
                else:
                    arr = np.concatenate([views_main[wid][name][:k] for wid, k in reqs], axis=0)
                    t = torch.from_numpy(arr)
                merged[name] = t.to(device, non_blocking=(device == "cuda"))

            batch = V4TensorBatch(**merged)
            with torch.inference_mode():
                logits = actor(batch).detach().cpu().numpy()

            for wid, s0, s1 in slices:
                resp_qs[wid].put(logits[s0:s1])
    finally:
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        for s in shms:
            try:
                s.close()
                s.unlink()
            except Exception:
                pass

    elapsed = time.perf_counter() - t0
    agg_json = {
        "model": str(model_path),
        "model_sha256": model_sha,
        "elapsed_sec": elapsed,
        "n_games": agg["n_games"],
        "outcomes": dict(agg["outcomes"]),
        "total_rons": agg["total_rons"],
        "total_multi_rons": agg["total_multi_rons"],
        "total_locked_rons": agg["total_locked_rons"],
        "total_ron_hu_loss": agg["total_ron_hu_loss"],
        "total_ron_net_loss": agg["total_ron_net_loss"],
        "ron_causes": dict(agg["ron_causes"]),
        "ron_cause_losses": {k: list(v) for k, v in agg["ron_cause_losses"].items()},
        "buckets": {k: list(v) for k, v in agg["buckets"].items()},
    }
    (out_dir / "audit.json").write_text(json.dumps(agg_json, indent=2), encoding="utf-8")
    md = _format_report(agg_json, str(model_path), model_sha, elapsed)
    (out_dir / "audit.md").write_text(md, encoding="utf-8")
    print(f"\nSaved report to {out_dir / 'audit.md'}", flush=True)
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
