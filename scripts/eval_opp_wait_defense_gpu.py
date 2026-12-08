"""GPU-batched fixed-wall live evaluation of OpponentWaitNet-powered same-shanten defense
on top of current champion pon-v1 (4CD8AE94).

Runs BOTH pon-v1 and OpponentWaitNet purely on GPU inside the main process (zero worker
overhead), mapping V4TensorBatch tensors 1:1 to OpponentWaitNet inputs.
Tests 5 principled risk-vs-efficiency operating points (W1..W5) on 3,000 fixed-wall games
each, then automatically runs 10,000 fixed-wall games on the best positive config!
"""
from __future__ import annotations

import argparse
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
BOOTSTRAP_SEED = 20261208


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


def _build_schedule(games: int, seed_start: int):
    out = []
    for i in range(games):
        wall_idx = i // 6
        pair = SEAT_PAIRS[i % 6]
        seed = seed_start + wall_idx
        dealer = wall_idx % 4
        out.append((wall_idx, seed, dealer, pair))
    return out


def _prepare_opp_wait_from_v4_batch(batch, sub_idx, device):
    """Exact 1:1 GPU tensor mapping from V4TensorBatch[sub_idx] -> OpponentWaitNet inputs (zero copy of huge post-hand tensors)."""
    import torch
    import torch.nn.functional as F
    from train_opp_wait_net import MAX_OPP_SEQ

    B = int(sub_idx.shape[0])
    wall_rem = batch.context[sub_idx, 0].to(dtype=torch.float32)                            # already / 108.0
    is_hot = (batch.hot_discard_player[sub_idx] == 0).to(dtype=torch.float32)               # (B,)
    self_hand = torch.round(batch.hand_tiles[sub_idx, :, 0].to(dtype=torch.float32) * 4.0)  # (B, 27)
    all_vis = torch.round(batch.hand_tiles[sub_idx, :, 1].to(dtype=torch.float32) * 4.0)    # (B, 27)
    dtiles = batch.discard_tiles[sub_idx].to(dtype=torch.long)                              # (B, 72)
    dplayers = batch.discard_players[sub_idx].to(dtype=torch.long)                          # (B, 72)
    dcalled = batch.discard_called[sub_idx].to(dtype=torch.float32)                         # (B, 72)
    dlen = batch.discard_valid[sub_idx].sum(dim=1).to(dtype=torch.long)                     # (B,)
    opp_river = torch.round(batch.player_tiles[sub_idx, 1:4, :, 0].to(dtype=torch.float32) * 4.0)
    opp_called = torch.round(batch.player_tiles[sub_idx, 1:4, :, 1].to(dtype=torch.float32) * 4.0)
    opp_meld = torch.round(batch.player_tiles[sub_idx, 1:4, :, 2].to(dtype=torch.float32) * 4.0)
    opp_sum = batch.player_summary[sub_idx, 1:4, :].to(dtype=torch.float32)
    opp_ready = batch.ready_kinds[sub_idx, 1:4].to(dtype=torch.long)

    pos72 = torch.arange(72, device=device).unsqueeze(0)
    valid72 = pos72 < dlen.unsqueeze(1)
    rec4_m = valid72 & (pos72 >= (dlen.unsqueeze(1) - 4))
    rec4_cnt = torch.zeros((B, 28), device=device, dtype=torch.float32)
    rec4_cnt.scatter_add_(1, dtiles.clamp(max=27), rec4_m.float())
    global_rec4 = (rec4_cnt[:, :27] > 0.5).float()

    turn_frac = (pos72.float() + 1.0) / 72.0
    seq_tiles = torch.full((B, 3, MAX_OPP_SEQ), 27, device=device, dtype=torch.long)
    seq_turn = torch.zeros((B, 3, MAX_OPP_SEQ), device=device, dtype=torch.float32)
    seq_called = torch.zeros((B, 3, MAX_OPP_SEQ), device=device, dtype=torch.float32)
    seq_valid = torch.zeros((B, 3, MAX_OPP_SEQ), device=device, dtype=torch.float32)
    opp_last_turn = torch.zeros((B, 3, 27), device=device, dtype=torch.float32)
    opp_first_turn = torch.ones((B, 3, 27), device=device, dtype=torch.float32)

    for r in range(3):
        rel_id = r + 1
        m_r = valid72 & (dplayers == rel_id)
        key = torch.where(m_r, pos72 + 100, pos72)
        order = torch.argsort(key, dim=1)
        tail_idx = order[:, -MAX_OPP_SEQ:]
        tail_m = torch.gather(m_r, 1, tail_idx)
        tail_t = torch.gather(dtiles, 1, tail_idx)
        tail_c = torch.gather(dcalled, 1, tail_idx)
        tail_tf = torch.gather(turn_frac.expand(B, -1), 1, tail_idx)

        seq_tiles[:, r] = torch.where(tail_m, tail_t, torch.full_like(tail_t, 27))
        seq_turn[:, r] = torch.where(tail_m, tail_tf, torch.zeros_like(tail_tf))
        seq_called[:, r] = torch.where(tail_m, tail_c, torch.zeros_like(tail_c))
        seq_valid[:, r] = tail_m.float()

        t_clamped = dtiles.clamp(max=27)
        lt = torch.zeros((B, 28), device=device, dtype=torch.float32)
        lt.scatter_reduce_(1, t_clamped, torch.where(m_r, turn_frac.expand(B, -1), torch.zeros((B, 72), device=device)), reduce="amax", include_self=True)
        opp_last_turn[:, r] = lt[:, :27]

        ft = torch.ones((B, 28), device=device, dtype=torch.float32)
        ft.scatter_reduce_(1, t_clamped, torch.where(m_r, turn_frac.expand(B, -1), torch.ones((B, 72), device=device)), reduce="amin", include_self=True)
        opp_first_turn[:, r] = torch.where(opp_river[:, r] > 0.5, ft[:, :27], torch.zeros((B, 27), device=device))

    all_vis_3 = all_vis.unsqueeze(1).expand(-1, 3, -1)
    self_hand_3 = self_hand.unsqueeze(1).expand(-1, 3, -1)
    table_vis_3 = (all_vis_3 - self_hand_3).clamp(min=0.0, max=4.0)
    grec4_3 = global_rec4.unsqueeze(1).expand(-1, 3, -1)

    meld_suit = opp_meld.view(B, 3, 3, 9).sum(dim=-1)
    meld_suit_ratio = (meld_suit / meld_suit.sum(dim=-1, keepdim=True).clamp_min(1.0)).repeat_interleave(9, dim=-1)
    river_suit = opp_river.view(B, 3, 3, 9).sum(dim=-1)
    river_suit_ratio = (river_suit / river_suit.sum(dim=-1, keepdim=True).clamp_min(1.0)).repeat_interleave(9, dim=-1)

    or_39 = (opp_river > 0.5).view(B, 3, 3, 9)
    suji_39 = torch.zeros_like(or_39)
    suji_39[:, :, :, 3:] |= or_39[:, :, :, :-3]
    suji_39[:, :, :, :-3] |= or_39[:, :, :, 3:]
    opp_suji = suji_39.view(B, 3, 27).float()

    vis_39 = (all_vis_3 >= 2.5).view(B, 3, 3, 9)
    kabe_39 = torch.zeros_like(vis_39)
    kabe_39[:, :, :, 1:] |= vis_39[:, :, :, :-1]
    kabe_39[:, :, :, :-1] |= vis_39[:, :, :, 1:]
    kabe = kabe_39.view(B, 3, 27).float()

    ranks = (torch.arange(27, device=device) % 9).view(1, 1, 27).expand(B, 3, -1)
    is_term = ((ranks == 0) | (ranks == 8)).float()
    is_28 = ((ranks == 1) | (ranks == 7)).float()
    is_cf = torch.zeros((1, 1, 27), device=device, dtype=torch.float32)
    is_cf[:, :, 16] = 1.0
    is_cf[:, :, 18] = 1.0
    is_cf = is_cf.expand(B, 3, -1)

    tile_feats = torch.stack(
        (
            opp_river / 4.0,
            (opp_river > 0.5).float(),
            opp_called / 4.0,
            opp_meld / 4.0,
            (opp_meld > 0.5).float(),
            meld_suit_ratio,
            river_suit_ratio,
            all_vis_3 / 4.0,
            (all_vis_3 >= 3.5).float(),
            table_vis_3 / 4.0,
            (table_vis_3 < 0.5).float(),
            self_hand_3 / 4.0,
            grec4_3,
            opp_last_turn,
            opp_first_turn,
            opp_suji,
            kabe,
            is_term,
            is_28,
            is_cf,
        ),
        dim=-1,
    )

    ready_oh = F.one_hot(opp_ready.clamp(min=0, max=2), num_classes=3).float()
    has_bean = (opp_sum[:, :, 4:7].sum(dim=-1, keepdim=True) > 0.01).float()
    has_ready = ((opp_ready != 0) | (opp_sum[:, :, 10] > 0.5)).unsqueeze(-1).float()
    is_hot_3 = is_hot.view(B, 1, 1).expand(-1, 3, 1)
    has_passport = ((has_bean > 0.5) | (has_ready > 0.5) | (is_hot_3 > 0.5)).float()
    wall_3 = wall_rem.view(B, 1, 1).expand(-1, 3, 1)
    ctx_feats = torch.cat((opp_sum, ready_oh, wall_3, is_hot_3, has_passport), dim=-1)

    return (
        tile_feats.reshape(B * 3, 27, 20),
        seq_tiles.reshape(B * 3, MAX_OPP_SEQ),
        seq_turn.reshape(B * 3, MAX_OPP_SEQ),
        seq_called.reshape(B * 3, MAX_OPP_SEQ),
        seq_valid.reshape(B * 3, MAX_OPP_SEQ),
        ctx_feats.reshape(B * 3, 21),
    )


def _apply_waitnet_defense_gpu(
    batch,
    base_logits,
    cand_row_mask,
    wait_net,
    cfg: dict,
):
    """Apply unidirectional non-negative same-shanten defense residual on GPU using OpponentWaitNet."""
    import torch
    from gymj.v4_features import V4_DISCARD_TYPE, V4_RON_TYPE, V4_TSUMO_TYPE

    device = base_logits.device
    legal_hu = batch.action_legal & ((batch.action_type == V4_TSUMO_TYPE) | (batch.action_type == V4_RON_TYPE))
    has_hu = legal_hu.any(dim=1)
    legal_d = batch.selectable_actions[:, :27] & (batch.action_type[:, :27] == V4_DISCARD_TYPE)
    orig_act = base_logits.argmax(dim=1)
    is_disc_orig = cand_row_mask & (orig_act < 27) & (~has_hu) & (legal_d.sum(dim=1) >= 2)
    orig_is_cf = (orig_act == 16) | (orig_act == 18)
    row_cand = is_disc_orig & (~orig_is_cf)
    if not row_cand.any():
        return base_logits, 0

    # Only run OpponentWaitNet on candidate discard rows (zero copy of full V4TensorBatch!)
    sub_idx = torch.where(row_cand)[0]
    inputs = _prepare_opp_wait_from_v4_batch(batch, sub_idx, device)
    _, _, logit_rt, _ = wait_net(*inputs)
    p_opp = torch.sigmoid(logit_rt).view(-1, 3, 27)
    p_ron = 1.0 - torch.prod(1.0 - p_opp, dim=1)  # (K, 27)

    K = len(sub_idx)
    sub_logits = base_logits[sub_idx, :27]
    sub_orig = orig_act[sub_idx]
    row_k = torch.arange(K, device=device)
    p_orig = p_ron[row_k, sub_orig].unsqueeze(1)  # (K, 1)

    p_min = float(cfg["p_min"])
    high_risk = p_orig.squeeze(1) >= p_min
    if not high_risk.any():
        return base_logits, 0

    # Narrow further ONLY to high-risk rows before slicing discard_post_hand_tiles!
    hr_local = torch.where(high_risk)[0]
    hr_global = sub_idx[hr_local]
    M = len(hr_global)
    row_m = torch.arange(M, device=device)

    hr_logits = sub_logits[hr_local]
    hr_orig = sub_orig[hr_local]
    hr_p_ron = p_ron[hr_local]
    hr_p_orig = p_orig[hr_local]
    hr_legal_d = legal_d[hr_global]

    summary = batch.discard_post_hand_summary[hr_global].float()
    tiles = batch.discard_post_hand_tiles[hr_global].float()
    route_prog = summary[:, :, 1:4]
    best_prog = route_prog.amax(dim=-1)
    shanten = torch.round(8.0 - 9.0 * best_prog)
    orig_sh = shanten[row_m, hr_orig].unsqueeze(1)

    route_is_best = route_prog >= (best_prog.unsqueeze(-1) - 1e-4)
    eff = ((tiles[:, :, :, 3:6] * route_is_best.unsqueeze(2).float()).amax(dim=-1).sum(dim=-1) * 4.0).clamp_min(0.0)
    lw = (summary[:, :, 32] * 108.0).clamp_min(0.0)
    big_r = torch.stack((summary[:, :, 2], summary[:, :, 3], summary[:, :, 10], summary[:, :, 16], summary[:, :, 22]), dim=-1).amax(dim=-1)

    orig_eff = eff[row_m, hr_orig].unsqueeze(1)
    orig_lw = lw[row_m, hr_orig].unsqueeze(1)
    orig_big = big_r[row_m, hr_orig].unsqueeze(1)

    is_cf = torch.zeros((1, 27), device=device, dtype=torch.bool)
    is_cf[:, 16] = True
    is_cf[:, 18] = True
    is_orig = torch.arange(27, device=device).unsqueeze(0) == hr_orig.unsqueeze(1)

    eff_loss = (orig_eff - eff).clamp_min(0.0)
    lw_loss = (orig_lw - lw).clamp_min(0.0)
    p_drop = (hr_p_orig - hr_p_ron).clamp_min(0.0)

    # Strict same-shanten, no-fixed-chicken, no-big-hand-break, live-wait-at-tenpai guardrails
    base_elig = (
        hr_legal_d
        & (~is_orig)
        & (~is_cf)
        & (shanten <= orig_sh + 0.1)
        & (big_r >= orig_big - 0.05)
        & ((orig_sh >= 0.5) | (lw >= 0.5))
        & (p_drop > 0.01)
    )
    if cfg.get("combo_w1_w4", False):
        # W1 zero-eff-loss (for p_orig >= 0.05) OR W4 high-conf sniper (for p_orig >= 0.20 & eff_loss <= 6)
        w1_elig = base_elig & (eff_loss <= 0.1) & ((orig_sh >= 0.5) | (lw_loss <= 0.1))
        w4_elig = base_elig & (hr_p_orig >= float(cfg["sniper_p_min"])) & (eff_loss <= float(cfg["max_eff_loss"]) + 0.1)
        elig = w1_elig | w4_elig
        if not elig.any():
            return base_logits, 0
        is_sh0 = (orig_sh < 0.5).float()
        bonus_w1 = float(cfg["w1_lam_ron"]) * p_drop
        bonus_w4 = (
            float(cfg["lam_ron"]) * p_drop
            - float(cfg["lam_eff"]) * eff_loss
            - float(cfg["lam_lw"]) * is_sh0 * lw_loss
        )
        net_bonus = torch.where(w1_elig, torch.maximum(bonus_w1, bonus_w4), bonus_w4)
    else:
        elig = base_elig & (eff_loss <= float(cfg["max_eff_loss"]) + 0.1)
        if not elig.any():
            return base_logits, 0
        is_sh0 = (orig_sh < 0.5).float()
        net_bonus = (
            float(cfg["lam_ron"]) * p_drop
            - float(cfg["lam_eff"]) * eff_loss
            - float(cfg["lam_lw"]) * is_sh0 * lw_loss
        )
    delta = torch.where(elig, torch.relu(net_bonus), torch.zeros_like(net_bonus))
    new_hr = hr_logits + delta
    new_act = new_hr.argmax(dim=1)
    flips = int((new_act != hr_orig).sum().item())
    if flips == 0:
        return base_logits, 0

    out = base_logits.clone()
    out[hr_global, :27] = new_hr
    return out, flips


def _play_batch_worker(batch_items, env, eval_dual):
    gymj = env.gymj
    ActionEncoder = gymj.ActionEncoder
    DecisionFeatureEncoder = gymj.DecisionFeatureEncoder

    games = []
    for wall_idx, seed, dealer, pair in batch_items:
        ar = gymj.Arena(seed=seed, dealer=dealer)
        ar.start_round()
        games.append({"wall_idx": wall_idx, "pair": set(pair), "arena": ar})

    active = list(games)
    while active:
        pending, sides, next_active = [], [], []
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
                    pending.append((g, enc, DecisionFeatureEncoder.encode(ar, p)))
                    sides.append(0 if p in g["pair"] else 1)
                    next_active.append(g)
                    break
        if pending:
            all_logits = eval_dual([row[2] for row in pending], np.asarray(sides, dtype=np.uint8))
            for (g, enc, _), logits in zip(pending, all_logits):
                choice = int(np.argmax(logits))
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
        if res.reason.name == "RON":
            if int(res.fangpao_player) in pair:
                cand_fp += 1
            else:
                base_fp += 1
        for hd in ar.round_settlement.hu_settlements:
            if int(hd.player_id) in pair:
                cand_hu += 1
            else:
                base_hu += 1
        results.append({
            "wall_idx": g["wall_idx"],
            "cand_sum": cand_sum,
            "cats": cats,
            "cand_hu": cand_hu,
            "base_hu": base_hu,
            "cand_fp": cand_fp,
            "base_fp": base_fp,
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

    def eval_dual(feats, sides_np):
        n = len(feats)
        max_b = next(iter(views.values())).shape[0]
        if n <= max_b:
            fvn.fill_v4_views(feats, views, env)
            req_queue.put(("infer", wid, (n, sides_np.tobytes())))
            return resp_conn.recv()
        out = None
        pos = 0
        while pos < n:
            k = min(max_b, n - pos)
            fvn.fill_v4_views(feats[pos : pos + k], views, env)
            req_queue.put(("infer", wid, (k, sides_np[pos : pos + k].tobytes())))
            lc = resp_conn.recv()
            if out is None:
                out = np.empty((n, lc.shape[1]), dtype=np.float32)
            out[pos : pos + k] = lc
            pos += k
        return out

    try:
        while True:
            batch_items = resp_conn.recv()
            if batch_items is None:
                break
            res = _play_batch_worker(batch_items, env, eval_dual)
            req_queue.put(("done", wid, res))
    except BaseException:
        import traceback
        req_queue.put(("error", wid, traceback.format_exc()))
        raise
    finally:
        req_queue.put(("exit", wid, 0))
        shm.close()


def _summarize(name: str, cfg: dict, results: list[dict], flips: int, dt: float) -> dict:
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
    return {
        "name": name,
        "cfg": cfg,
        "games": n_games,
        "seconds": round(dt, 1),
        "mean": mean,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "se": se,
        "z": z,
        "p_one": p_one,
        "flips_per_sr": flips / n_seats,
        "cats": [sum(r["cats"][k] for r in results) for k in range(5)],
        "cand_hu": sum(r["cand_hu"] for r in results),
        "base_hu": sum(r["base_hu"] for r in results),
        "cand_fp": sum(r["cand_fp"] for r in results),
        "base_fp": sum(r["base_fp"] for r in results),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", default=str(Path(__file__).resolve().parents[1] / "python"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--wait-net", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sweep-games", type=int, default=3000)
    parser.add_argument("--confirm-games", type=int, default=10000)
    parser.add_argument("--seed-start", type=int, default=932000001)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-games", type=int, default=120)
    parser.add_argument("--final-10k-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _bind_runtime(args.runtime)

    import torch
    from gymj._gymj import Arena, DecisionFeatureEncoder
    from gymj.v4_agent import V4Agent
    from gymj.v4_features import V4TensorBatch, tensorize_v4_decisions
    from train_opp_wait_net import OpponentWaitNet

    torch.set_num_threads(2)
    model_path = Path(args.model)
    actor = V4Agent.from_checkpoint(str(model_path), device="cuda", greedy=True).actor.eval()
    wckpt = torch.load(args.wait_net, map_location="cpu", weights_only=False)
    wait_net = OpponentWaitNet(tile_dim=20, ctx_dim=21, hidden=int(wckpt["hidden"])).to("cuda").eval()
    wait_net.load_state_dict(wckpt["state_dict"], strict=True)
    print(f"Loaded pon-v1 ({_sha256_file(model_path)[:12]}) + OpponentWaitNet (val_PR_AUC={wckpt['val_pr_auc']:.4f})", flush=True)

    probe = Arena(seed=1, dealer=0)
    probe.start_round()
    sb = tensorize_v4_decisions([DecisionFeatureEncoder.encode(probe, int(probe.current_decision().player))])
    max_batch = max(args.batch_games + 16, 64)
    specs, shm_size = _build_shm_layout(sb, max_batch)

    configs = [
        ("W1_ZERO_EFF", {"p_min": 0.05, "max_eff_loss": 0, "lam_ron": 18.0, "lam_eff": 0.0, "lam_lw": 0.0}),
        ("W2_CONSERVATIVE", {"p_min": 0.12, "max_eff_loss": 3, "lam_ron": 14.0, "lam_eff": 0.55, "lam_lw": 0.75}),
        ("W3_BALANCED", {"p_min": 0.10, "max_eff_loss": 6, "lam_ron": 18.0, "lam_eff": 0.45, "lam_lw": 0.60}),
        ("W4_SNIPER_HI20", {"p_min": 0.20, "max_eff_loss": 8, "lam_ron": 22.0, "lam_eff": 0.35, "lam_lw": 0.50}),
        ("W5_AGGRESSIVE", {"p_min": 0.06, "max_eff_loss": 12, "lam_ron": 24.0, "lam_eff": 0.25, "lam_lw": 0.35}),
    ]

    ctx = mp.get_context("spawn")
    req_queue = ctx.Queue()
    shms, views_by_worker, send_conns, procs = [], [], [], []
    all_res = []

    def run_eval(name: str, cfg: dict, n_games: int, seed_start: int):
        t0 = time.perf_counter()
        sched = _build_schedule(n_games, seed_start)
        batches = [sched[i : i + args.batch_games] for i in range(0, len(sched), args.batch_games)]
        b_iter = iter(batches)
        in_flight = 0
        for wid in range(args.workers):
            nxt = next(b_iter, None)
            if nxt is not None:
                send_conns[wid].send(nxt)
                in_flight += 1

        results = []
        total_flips = 0
        while in_flight > 0:
            kind, wid, payload = req_queue.get()
            if kind == "infer":
                n0, sb0 = payload
                pending = [(wid, n0, np.frombuffer(sb0, dtype=np.uint8))]
                while len(pending) < args.workers:
                    try:
                        m2 = req_queue.get_nowait()
                    except Exception:
                        break
                    if m2[0] == "infer":
                        nk, sbk = m2[2]
                        pending.append((m2[1], nk, np.frombuffer(sbk, dtype=np.uint8)))
                    elif m2[0] == "done":
                        results.extend(m2[2])
                        in_flight -= 1
                        nxt = next(b_iter, None)
                        if nxt is not None:
                            send_conns[m2[1]].send(nxt)
                            in_flight += 1
                    elif m2[0] == "error":
                        raise RuntimeError(f"worker {m2[1]} failed:\n{m2[2]}")

                if len(pending) == 1:
                    w0, n0, s0 = pending[0]
                    vw = views_by_worker[w0]
                    cpu_arrs = {k: vw[k][:n0] for k, _, _, _ in specs}
                    sides_all = s0
                else:
                    cpu_arrs = {
                        k: np.concatenate([views_by_worker[w][k][:n] for w, n, _ in pending], axis=0)
                        for k, _, _, _ in specs
                    }
                    sides_all = np.concatenate([s for _, _, s in pending], axis=0)

                tot_n = len(sides_all)
                out_np = np.empty((tot_n, 87), dtype=np.float32)
                max_gpu_chunk = 320
                with torch.inference_mode():
                    for c0 in range(0, tot_n, max_gpu_chunk):
                        c1 = min(tot_n, c0 + max_gpu_chunk)
                        tb = V4TensorBatch(**{k: torch.from_numpy(v[c0:c1]).to("cuda", non_blocking=True) for k, v in cpu_arrs.items()})
                        logits = actor(tb)
                        cand_mask = torch.from_numpy(sides_all[c0:c1] == 0).to("cuda", dtype=torch.bool)
                        if cand_mask.any():
                            logits, fl = _apply_waitnet_defense_gpu(tb, logits, cand_mask, wait_net, cfg)
                            total_flips += fl
                        out_np[c0:c1] = logits.cpu().numpy()

                off = 0
                for w, n, _ in pending:
                    send_conns[w].send(out_np[off : off + n])
                    off += n
            elif kind == "done":
                results.extend(payload)
                in_flight -= 1
                nxt = next(b_iter, None)
                if nxt is not None:
                    send_conns[wid].send(nxt)
                    in_flight += 1
            elif kind == "error":
                raise RuntimeError(f"worker {wid} failed:\n{payload}")

        dt = time.perf_counter() - t0
        st = _summarize(name, cfg, results, total_flips, dt)
        print(
            f"  DONE {name:18s} ({n_games:5d}g in {dt:5.1f}s, {n_games/dt:4.1f} g/s) | "
            f"dEV={st['mean']:+.4f} [{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}] (SE={st['se']:.4f}, z={st['z']:+.2f}, p={st['p_one']:.4f}) | "
            f"flips={st['flips_per_sr']:.3f}/sr | HU {st['cand_hu']} vs {st['base_hu']} | FP {st['cand_fp']} vs {st['base_fp']} | cats={st['cats']}",
            flush=True,
        )
        return st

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

        if args.final_10k_only:
            final_cfgs = [
                ("W1_ZERO_EFF_10K", {"p_min": 0.05, "max_eff_loss": 0, "lam_ron": 18.0, "lam_eff": 0.0, "lam_lw": 0.0}),
                ("W1_PLUS_W4_10K", {
                    "combo_w1_w4": True,
                    "p_min": 0.05,
                    "sniper_p_min": 0.20,
                    "max_eff_loss": 6,
                    "w1_lam_ron": 18.0,
                    "lam_ron": 22.0,
                    "lam_eff": 0.35,
                    "lam_lw": 0.50,
                }),
            ]
            print(f"\n=== Final Fresh {args.confirm_games}-Game Independent Verification (seed_start={args.seed_start}) ===", flush=True)
            for name, cfg in final_cfgs:
                all_res.append(run_eval(name, cfg, args.confirm_games, args.seed_start))
        else:
            print(f"\n=== Phase 1: 5-Config Sweep ({args.sweep_games} fixed-wall games each) ===", flush=True)
            for name, cfg in configs:
                all_res.append(run_eval(name, cfg, args.sweep_games, args.seed_start))

            best = max(all_res, key=lambda x: x["mean"])
            if best["mean"] > 0.02 and args.confirm_games > args.sweep_games:
                print(f"\n=== Phase 2: 10,000-Game Confirmation on Best Config {best['name']} ===", flush=True)
                conf = run_eval(best["name"] + "_10K", best["cfg"], args.confirm_games, args.seed_start + 5000)
                all_res.append(conf)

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
        "# OpponentWaitNet Same-Shanten Defense — Live GPU Fixed-Wall Evaluation",
        "",
        f"- Base Champion: `{model_path}`",
        f"- Wait Predictor: `{args.wait_net}`",
        "",
        "| Config | Games | ΔEV/sr | 95% CI | SE | z | p (1-sided) | Flips/sr | Hu (C vs B) | FP (C vs B) | ΔHu / ΔChkn / ΔResp / ΔBean / ΔCJ |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for st in all_res:
        c = st["cats"]
        lines.append(
            f"| `{st['name']}` | {st['games']} | **`{st['mean']:+.4f}`** | `[{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}]` | "
            f"{st['se']:.4f} | **{st['z']:+.2f}** | {st['p_one']:.4f} | {st['flips_per_sr']:.3f} | "
            f"{st['cand_hu']} vs {st['base_hu']} | {st['cand_fp']} vs {st['base_fp']} | "
            f"{c[0]:+d} / {c[1]:+d} / {c[2]:+d} / {c[3]:+d} / {c[4]:+d} |"
        )
    md = "\n".join(lines) + "\n"
    (out_dir / "eval_summary.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    (out_dir / "eval_summary.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
