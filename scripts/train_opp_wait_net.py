"""Train and evaluate OpponentWaitNet (weight-shared per-opponent Suit-Conv1D + Chronological River GRU)
on the 20,000-game pon-v1 opponent-wait dataset, strictly split by episode_seed (80/10/10%).

Compares OpponentWaitNet head-to-head against the handcrafted public danger score on:
  - ROC-AUC and PR-AUC (Average Precision) over self's legal discards
  - Precision / Recall at Top-0.5%, 1%, 2%, 5% highest-risk legal discards
  - Probability calibration buckets (5-10%, 10-20%, 20-35%, 35-50%, 50%+)
  - Threat-state breakdown (opp_ready, opp_bean, opp_meld>=2, hot_cannon)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


MAX_OPP_SEQ = 20


def _split_seeds(seeds: np.ndarray) -> np.ndarray:
    """Deterministic seed-grouped split: 0=train (80%), 1=val (10%), 2=test (10%)."""
    # Fast vectorized hash on int64 seeds
    u = (seeds.astype(np.uint64) * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)) >> np.uint64(32)
    m = (u % np.uint64(1000)).astype(np.int32)
    out = np.zeros(len(seeds), dtype=np.int8)
    out[(m >= 800) & (m < 900)] = 1
    out[m >= 900] = 2
    return out


def _unpack_bits27(masks: np.ndarray) -> np.ndarray:
    """Unpack uint32 (...,) 27-bit masks to float32 (..., 27)."""
    shifts = np.arange(27, dtype=np.uint32)
    return ((masks[..., None] >> shifts) & np.uint32(1)).astype(np.float32)


def _handcrafted_danger_score(
    self_hand: np.ndarray,
    all_vis: np.ndarray,
    opp_river: np.ndarray,
    opp_meld: np.ndarray,
    opp_sum: np.ndarray,
    opp_ready: np.ndarray,
    discard_tiles: np.ndarray,
    discard_len: np.ndarray,
    is_hot: np.ndarray,
) -> np.ndarray:
    """Exact replica of our previous handcrafted public danger score for fair baseline comparison."""
    N = len(self_hand)
    table_vis = np.clip(all_vis.astype(np.float32) - self_hand.astype(np.float32), 0.0, 3.0)
    opp_r_bool = opp_river > 0  # (N, 3, 27)
    opp_ready_m = (opp_ready != 0) | (opp_sum[:, :, 10] > 0.5)  # (N, 3)
    opp_bean_m = opp_sum[:, :, 4:7].sum(axis=-1) > 0.01         # (N, 3)
    opp_meld2_m = np.round(opp_sum[:, :, 8] * 4.0) >= 1.5       # (N, 3)
    opp_threat_m = opp_ready_m | opp_bean_m | opp_meld2_m       # (N, 3)
    has_any_threat = opp_threat_m.any(axis=1, keepdims=True)
    has_any_ready = opp_ready_m.any(axis=1, keepdims=True)

    genb_all_threat = has_any_threat & (opp_r_bool | (~opp_threat_m[:, :, None])).all(axis=1)
    genb_any_threat = (opp_r_bool & opp_threat_m[:, :, None]).any(axis=1)
    genb_all_ready = has_any_ready & (opp_r_bool | (~opp_ready_m[:, :, None])).all(axis=1)

    # Recent 4 global discards
    pos = np.arange(72)[None, :]
    rec_m = (pos < discard_len[:, None]) & (pos >= (discard_len[:, None].astype(np.int32) - 4))
    recent_pass = np.zeros((N, 28), dtype=np.float32)
    rows_idx = np.broadcast_to(np.arange(N)[:, None], (N, 72))
    np.add.at(recent_pass, (rows_idx[rec_m], discard_tiles[rec_m]), 1.0)
    recent_pass_bool = recent_pass[:, :27] > 0.5

    # Suji
    tr_any = (opp_r_bool & opp_threat_m[:, :, None]).any(axis=1).reshape(N, 3, 9)
    suji = np.zeros((N, 3, 9), dtype=np.bool_)
    suji[:, :, 3:] |= tr_any[:, :, :-3]
    suji[:, :, :-3] |= tr_any[:, :, 3:]
    suji = suji.reshape(N, 27)

    # Kabe
    v39 = all_vis.reshape(N, 3, 9) >= 3
    kabe = np.zeros((N, 3, 9), dtype=np.bool_)
    kabe[:, :, 1:] |= v39[:, :, :-1]
    kabe[:, :, :-1] |= v39[:, :, 1:]
    kabe = kabe.reshape(N, 27)

    # Flush pressure
    om_suit = (opp_meld.reshape(N, 3, 3, 9) > 0).any(axis=-1)  # (N, 3, 3)
    single_m2 = opp_meld2_m & (om_suit.sum(axis=-1) == 1)
    fl_suit = (om_suit & single_m2[:, :, None]).any(axis=1)    # (N, 3)
    in_flush = np.repeat(fl_suit, 9, axis=1)                   # (N, 27)

    ranks = np.arange(27) % 9
    is_mid = ((ranks >= 2) & (ranks <= 6))[None, :].astype(np.float32)
    is_28 = ((ranks == 1) | (ranks == 7))[None, :].astype(np.float32)

    # Gate by threat pressure (wall + any threat + hot)
    threat_mult = (
        1.0
        + 1.5 * is_hot[:, None].astype(np.float32)
        + 1.5 * has_any_ready.astype(np.float32)
        + 0.8 * opp_bean_m.any(axis=1, keepdims=True).astype(np.float32)
        + 0.6 * opp_meld2_m.any(axis=1, keepdims=True).astype(np.float32)
    )
    danger = (
        3.5 * (table_vis < 0.5)
        + 1.5 * ((table_vis >= 0.5) & (table_vis < 1.5))
        + 0.5 * ((table_vis >= 1.5) & (table_vis < 2.5))
        + 1.0 * is_mid
        + 0.4 * is_28
        + 2.5 * in_flush
        - 4.0 * genb_all_threat
        - 1.2 * (genb_any_threat & (~genb_all_threat))
        - 3.0 * genb_all_ready
        - 2.0 * recent_pass_bool
        - 0.6 * suji
        - 0.5 * kabe
    )
    return (danger * threat_mult).astype(np.float32)


def _prepare_batch_tensors(batch_dict: dict[str, torch.Tensor], device: torch.device):
    """Build per-opponent (B*3, ...) spatial, sequence, and scalar tensors on GPU directly from raw fields.

    Every input here corresponds 1:1 to tensors already present in V4TensorBatch.
    """
    B = batch_dict["wall_rem"].shape[0]
    wall_rem = batch_dict["wall_rem"].to(device=device, dtype=torch.float32) / 108.0   # (B,)
    is_hot = batch_dict["is_hot"].to(device=device, dtype=torch.float32)               # (B,)
    self_hand = batch_dict["self_hand"].to(device=device, dtype=torch.float32)         # (B, 27)
    all_vis = batch_dict["all_vis"].to(device=device, dtype=torch.float32)             # (B, 27)
    dtiles = batch_dict["discard_tiles"].to(device=device, dtype=torch.long)           # (B, 72)
    dplayers = batch_dict["discard_players"].to(device=device, dtype=torch.long)       # (B, 72)
    dcalled = batch_dict["discard_called"].to(device=device, dtype=torch.float32)      # (B, 72)
    dlen = batch_dict["discard_len"].to(device=device, dtype=torch.long)               # (B,)
    opp_river = batch_dict["opp_river"].to(device=device, dtype=torch.float32)         # (B, 3, 27)
    opp_called = batch_dict["opp_called"].to(device=device, dtype=torch.float32)       # (B, 3, 27)
    opp_meld = batch_dict["opp_meld"].to(device=device, dtype=torch.float32)           # (B, 3, 27)
    opp_sum = batch_dict["opp_sum"].to(device=device, dtype=torch.float32)             # (B, 3, 15)
    opp_ready = batch_dict["opp_ready"].to(device=device, dtype=torch.long)            # (B, 3)

    # Global recent-4 pass mask (B, 27)
    pos72 = torch.arange(72, device=device).unsqueeze(0)  # (1, 72)
    valid72 = pos72 < dlen.unsqueeze(1)
    rec4_m = valid72 & (pos72 >= (dlen.unsqueeze(1) - 4))
    rec4_cnt = torch.zeros((B, 28), device=device, dtype=torch.float32)
    rec4_cnt.scatter_add_(1, dtiles.clamp(max=27), rec4_m.float())
    global_rec4 = (rec4_cnt[:, :27] > 0.5).float()  # (B, 27)

    # Global per-tile last-discard recency for each opponent rel in {1, 2, 3}
    # Build chronological river sequences of length MAX_OPP_SEQ per opponent (vectorized via sort!)
    turn_frac = (pos72.float() + 1.0) / 72.0  # (1, 72)
    seq_tiles = torch.full((B, 3, MAX_OPP_SEQ), 27, device=device, dtype=torch.long)
    seq_turn = torch.zeros((B, 3, MAX_OPP_SEQ), device=device, dtype=torch.float32)
    seq_called = torch.zeros((B, 3, MAX_OPP_SEQ), device=device, dtype=torch.float32)
    seq_valid = torch.zeros((B, 3, MAX_OPP_SEQ), device=device, dtype=torch.float32)
    opp_last_turn = torch.zeros((B, 3, 27), device=device, dtype=torch.float32)
    opp_first_turn = torch.ones((B, 3, 27), device=device, dtype=torch.float32)

    for r in range(3):
        rel_id = r + 1
        m_r = valid72 & (dplayers == rel_id)  # (B, 72)
        # Pack rightmost MAX_OPP_SEQ events of this opponent using stable sort key
        # Move matching positions to the right end preserving chronological order
        key = torch.where(m_r, pos72 + 100, pos72)  # matching get >=100 in order
        order = torch.argsort(key, dim=1)           # (B, 72), last MAX_OPP_SEQ are most recent matches
        tail_idx = order[:, -MAX_OPP_SEQ:]          # (B, 20)
        tail_m = torch.gather(m_r, 1, tail_idx)     # (B, 20)
        tail_t = torch.gather(dtiles, 1, tail_idx)
        tail_c = torch.gather(dcalled, 1, tail_idx)
        tail_tf = torch.gather(turn_frac.expand(B, -1), 1, tail_idx)

        seq_tiles[:, r] = torch.where(tail_m, tail_t, torch.full_like(tail_t, 27))
        seq_turn[:, r] = torch.where(tail_m, tail_tf, torch.zeros_like(tail_tf))
        seq_called[:, r] = torch.where(tail_m, tail_c, torch.zeros_like(tail_c))
        seq_valid[:, r] = tail_m.float()

        # Per-tile max turn fraction (recency) and min turn fraction (earliness) for this opp
        t_clamped = dtiles.clamp(max=27)
        lt = torch.zeros((B, 28), device=device, dtype=torch.float32)
        lt.scatter_reduce_(1, t_clamped, torch.where(m_r, turn_frac.expand(B, -1), torch.zeros((B, 72), device=device)), reduce="amax", include_self=True)
        opp_last_turn[:, r] = lt[:, :27]

        ft = torch.ones((B, 28), device=device, dtype=torch.float32)
        ft.scatter_reduce_(1, t_clamped, torch.where(m_r, turn_frac.expand(B, -1), torch.ones((B, 72), device=device)), reduce="amin", include_self=True)
        opp_first_turn[:, r] = torch.where(opp_river[:, r] > 0.5, ft[:, :27], torch.zeros((B, 27), device=device))

    # Expand shared board tensors to (B, 3, 27)
    all_vis_3 = all_vis.unsqueeze(1).expand(-1, 3, -1)
    self_hand_3 = self_hand.unsqueeze(1).expand(-1, 3, -1)
    table_vis_3 = (all_vis_3 - self_hand_3).clamp(min=0.0, max=4.0)
    grec4_3 = global_rec4.unsqueeze(1).expand(-1, 3, -1)

    # Suit-level meld & river concentration per opponent (B, 3, 3) -> repeat to (B, 3, 27)
    meld_suit = opp_meld.view(B, 3, 3, 9).sum(dim=-1)  # (B, 3, 3)
    meld_tot = meld_suit.sum(dim=-1, keepdim=True).clamp_min(1.0)
    meld_suit_ratio = (meld_suit / meld_tot).repeat_interleave(9, dim=-1)  # (B, 3, 27)

    river_suit = opp_river.view(B, 3, 3, 9).sum(dim=-1)  # (B, 3, 3)
    river_tot = river_suit.sum(dim=-1, keepdim=True).clamp_min(1.0)
    river_suit_ratio = (river_suit / river_tot).repeat_interleave(9, dim=-1)  # (B, 3, 27)

    # Suji & Kabe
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

    # Per-tile tensor: (B, 3, 27, 20)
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

    # Opponent scalar context: (B, 3, 21)
    ready_oh = F.one_hot(opp_ready.clamp(min=0, max=2), num_classes=3).float()  # (B, 3, 3)
    has_bean = (opp_sum[:, :, 4:7].sum(dim=-1, keepdim=True) > 0.01).float()
    has_ready = ((opp_ready != 0) | (opp_sum[:, :, 10] > 0.5)).unsqueeze(-1).float()
    is_hot_3 = is_hot.view(B, 1, 1).expand(-1, 3, 1)
    has_passport = ((has_bean > 0.5) | (has_ready > 0.5) | (is_hot_3 > 0.5)).float()
    wall_3 = wall_rem.view(B, 1, 1).expand(-1, 3, 1)

    ctx_feats = torch.cat((opp_sum, ready_oh, wall_3, is_hot_3, has_passport), dim=-1)  # (B, 3, 21)

    return (
        tile_feats.reshape(B * 3, 27, 20),
        seq_tiles.reshape(B * 3, MAX_OPP_SEQ),
        seq_turn.reshape(B * 3, MAX_OPP_SEQ),
        seq_called.reshape(B * 3, MAX_OPP_SEQ),
        seq_valid.reshape(B * 3, MAX_OPP_SEQ),
        ctx_feats.reshape(B * 3, 21),
    )


class OpponentWaitNet(nn.Module):
    """Lightweight weight-shared per-opponent wait & legal-Ron predictor (~95k params)."""

    def __init__(self, tile_dim: int = 20, ctx_dim: int = 21, hidden: int = 64):
        super().__init__()
        self.hidden = hidden
        self.tile_emb = nn.Embedding(28, 16, padding_idx=27)
        # Sequence GRU over opp's last 20 discards in chronological order
        self.seq_gru = nn.GRU(input_size=16 + 3, hidden_size=hidden, num_layers=1, batch_first=True)
        # Suit-aware 1D-Conv over 9 ranks per suit (3 layers -> receptive field 7 ranks, captures suji & kabe!)
        self.conv_in = nn.Conv1d(tile_dim, hidden, kernel_size=3, padding=1)
        self.conv_b1 = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
        )
        self.conv_b2 = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
        )
        self.ctx_mlp = nn.Sequential(
            nn.Linear(ctx_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        # Opponent summary fusion
        self.opp_fuse = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        # Heads
        self.head_has_ron = nn.Linear(hidden, 1)
        self.head_has_tenpai = nn.Linear(hidden, 1)
        self.tile_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),  # [logit_ron_tile, logit_tenpai_tile]
        )

    def forward(self, tile_feats, seq_tiles, seq_turn, seq_called, seq_valid, ctx_feats):
        N = tile_feats.shape[0]  # B * 3
        # 1. Chronological river sequence GRU
        emb = self.tile_emb(seq_tiles)  # (N, 20, 16)
        seq_in = torch.cat(
            (emb, seq_turn.unsqueeze(-1), seq_called.unsqueeze(-1), seq_valid.unsqueeze(-1)),
            dim=-1,
        )
        _, h_seq = self.seq_gru(seq_in)
        h_seq = h_seq.squeeze(0)  # (N, H)

        # 2. Per-suit 1D-Conv over (N*3, C, 9)
        x = tile_feats.view(N * 3, 9, -1).transpose(1, 2)  # (N*3, 20, 9)
        h = self.conv_in(x)
        h = h + self.conv_b1(h)
        h = h + self.conv_b2(h)
        h_tiles = F.gelu(h).transpose(1, 2).reshape(N, 27, self.hidden)  # (N, 27, H)
        h_pool = h_tiles.mean(dim=1)  # (N, H)

        # 3. Context MLP & fusion
        h_ctx = self.ctx_mlp(ctx_feats)
        h_opp = self.opp_fuse(torch.cat((h_seq, h_pool, h_ctx), dim=-1))  # (N, H)

        logit_has_ron = self.head_has_ron(h_opp).squeeze(-1)        # (N,)
        logit_has_tenpai = self.head_has_tenpai(h_opp).squeeze(-1)  # (N,)

        tile_cat = torch.cat((h_tiles, h_opp.unsqueeze(1).expand(-1, 27, -1)), dim=-1)  # (N, 27, 2H)
        t_out = self.tile_head(tile_cat)  # (N, 27, 2)
        return logit_has_ron, logit_has_tenpai, t_out[:, :, 0], t_out[:, :, 1]


def _roc_and_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Exact fast vectorized ROC-AUC and PR-AUC (Average Precision) without sklearn."""
    order = np.argsort(-y_score, kind="mergesort")
    y = y_true[order].astype(np.float64)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos <= 0 or n_neg <= 0:
        return 0.5, 0.0
    tp = np.cumsum(y)
    fp = np.cumsum(1.0 - y)
    tpr = tp / n_pos
    fpr = fp / n_neg
    # Trapezoidal ROC-AUC
    roc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    # Exact Average Precision (sum of precision at positive ranks / n_pos)
    prec = tp / (tp + fp)
    ap = float((prec * y).sum() / n_pos)
    return roc, ap


def _evaluate_predictions(name: str, y_true: np.ndarray, y_prob: np.ndarray, is_prob: bool = True) -> dict:
    roc, ap = _roc_and_pr_auc(y_true, y_prob)
    base_rate = float(y_true.mean())
    order = np.argsort(-y_prob, kind="mergesort")
    y_sorted = y_true[order]
    n_tot = len(y_true)
    n_pos = float(y_true.sum())

    topk = {}
    for pct in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
        k = max(1, int(round(n_tot * pct / 100.0)))
        hits = float(y_sorted[:k].sum())
        topk[f"top_{pct:g}%"] = {
            "k": k,
            "precision": hits / k,
            "recall": hits / max(n_pos, 1.0),
            "lift": (hits / k) / max(base_rate, 1e-9),
        }

    calib = {}
    if is_prob:
        edges = [(0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.35), (0.35, 0.50), (0.50, 1.01)]
        for lo, hi in edges:
            m = (y_prob >= lo) & (y_prob < hi)
            cnt = int(m.sum())
            if cnt > 0:
                calib[f"[{lo:.2f},{min(hi,1.0):.2f})"] = {
                    "n": cnt,
                    "pred_mean": float(y_prob[m].mean()),
                    "true_rate": float(y_true[m].mean()),
                }

    return {
        "name": name,
        "n_legal_tile_pairs": int(n_tot),
        "base_ron_rate": base_rate,
        "roc_auc": roc,
        "pr_auc": ap,
        "topk": topk,
        "calibration": calib,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")

    t0 = time.perf_counter()
    npz = np.load(Path(args.data_dir) / "opp_wait_dataset.npz")
    raw = {k: npz[k] for k in npz.files}
    N = len(raw["seed"])
    splits = _split_seeds(raw["seed"])
    tr_idx = np.where(splits == 0)[0]
    va_idx = np.where(splits == 1)[0]
    te_idx = np.where(splits == 2)[0]
    print(f"Loaded {N:,} discard states ({N*3:,} opp instances) in {time.perf_counter()-t0:.1f}s | train={len(tr_idx):,}, val={len(va_idx):,}, test={len(te_idx):,}", flush=True)

    # Move raw compact arrays to CPU torch tensors for ultra-fast batch indexing
    raw_t = {k: torch.from_numpy(v.astype(np.int64) if v.dtype == np.uint32 else v) for k, v in raw.items()}
    shifts27 = torch.arange(27, device=device, dtype=torch.int64)

    def get_batch(indices_np):
        idx = torch.from_numpy(indices_np)
        bd = {k: raw_t[k][idx] for k in ("wall_rem", "is_hot", "self_hand", "all_vis", "discard_tiles", "discard_players", "discard_called", "discard_len", "opp_river", "opp_called", "opp_meld", "opp_sum", "opp_ready")}
        inputs = _prepare_batch_tensors(bd, device)
        rm = raw_t["opp_ron_mask"][idx].to(device=device, dtype=torch.int64)     # (B, 3)
        tm = raw_t["opp_tenpai_mask"][idx].to(device=device, dtype=torch.int64)  # (B, 3)
        y_ron_tile = ((rm.unsqueeze(-1) >> shifts27) & 1).float().reshape(-1, 27)
        y_tenp_tile = ((tm.unsqueeze(-1) >> shifts27) & 1).float().reshape(-1, 27)
        y_has_ron = (rm != 0).float().reshape(-1)
        y_has_tenp = (tm != 0).float().reshape(-1)
        return inputs, y_has_ron, y_has_tenp, y_ron_tile, y_tenp_tile

    model = OpponentWaitNet(tile_dim=20, ctx_dim=21, hidden=args.hidden).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"OpponentWaitNet params: {n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def eval_split(indices_np):
        model.eval()
        tot_loss = 0.0
        n_b = 0
        all_p_any = []
        all_y_any = []
        all_legal = []
        with torch.inference_mode():
            for s in range(0, len(indices_np), args.batch_size * 2):
                sub = indices_np[s : s + args.batch_size * 2]
                inputs, y_hr, y_ht, y_rt, y_tt = get_batch(sub)
                l_hr, l_ht, l_rt, l_tt = model(*inputs)
                loss = F.binary_cross_entropy_with_logits(l_rt, y_rt)
                tot_loss += float(loss.item())
                n_b += 1

                p_opp = torch.sigmoid(l_rt).view(-1, 3, 27)
                p_any = 1.0 - torch.prod(1.0 - p_opp, dim=1)  # (b, 27)
                y_any = (y_rt.view(-1, 3, 27).sum(dim=1) > 0.5).float()
                leg = raw["self_hand"][sub] > 0
                all_p_any.append(p_any.cpu().numpy())
                all_y_any.append(y_any.cpu().numpy())
                all_legal.append(leg)
        p_mat = np.concatenate(all_p_any, axis=0)
        y_mat = np.concatenate(all_y_any, axis=0)
        l_mat = np.concatenate(all_legal, axis=0)
        roc, ap = _roc_and_pr_auc(y_mat[l_mat], p_mat[l_mat])
        return tot_loss / max(n_b, 1), roc, ap, p_mat, y_mat, l_mat

    best_ap = -1.0
    best_state = None
    best_ep = 0
    rng = np.random.default_rng(20261208)

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        perm = rng.permutation(tr_idx)
        tr_loss_sum = 0.0
        steps = 0
        for s in range(0, len(perm), args.batch_size):
            sub = perm[s : s + args.batch_size]
            inputs, y_hr, y_ht, y_rt, y_tt = get_batch(sub)
            l_hr, l_ht, l_rt, l_tt = model(*inputs)
            loss = (
                F.binary_cross_entropy_with_logits(l_rt, y_rt)
                + 0.35 * F.binary_cross_entropy_with_logits(l_tt, y_tt)
                + 0.25 * F.binary_cross_entropy_with_logits(l_hr, y_hr)
                + 0.15 * F.binary_cross_entropy_with_logits(l_ht, y_ht)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            steps += 1
        sched.step()
        val_bce, val_roc, val_ap, _, _, _ = eval_split(va_idx)
        print(
            f"  ep {ep:2d}/{args.epochs} ({time.perf_counter()-ep_t0:.1f}s) | "
            f"tr_loss={tr_loss_sum/steps:.4f} | val_bce={val_bce:.4f} | val_ROC={val_roc:.4f} | val_PR_AUC={val_ap:.4f}",
            flush=True,
        )
        if val_ap > best_ap:
            best_ap = val_ap
            best_state = copy.deepcopy(model.state_dict())
            best_ep = ep

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "hidden": args.hidden, "best_epoch": best_ep, "val_pr_auc": best_ap}, out_dir / "opp_wait_net.pt")

    # Evaluate on strictly sealed Test split (2,000 unseen games)
    te_bce, _, _, p_te, y_te, l_te = eval_split(te_idx)
    res_net = _evaluate_predictions("OpponentWaitNet (Test)", y_te[l_te], p_te[l_te], is_prob=True)

    # Handcrafted danger score on the exact same Test split
    hc_score = _handcrafted_danger_score(
        raw["self_hand"][te_idx],
        raw["all_vis"][te_idx],
        raw["opp_river"][te_idx],
        raw["opp_meld"][te_idx],
        raw["opp_sum"][te_idx].astype(np.float32),
        raw["opp_ready"][te_idx],
        raw["discard_tiles"][te_idx],
        raw["discard_len"][te_idx],
        raw["is_hot"][te_idx],
    )
    res_hc = _evaluate_predictions("Handcrafted Danger (Test)", y_te[l_te], hc_score[l_te], is_prob=False)

    # Also evaluate specifically on champion's actual chosen discard (`champ_act`)!
    champ_a = raw["champ_act"][te_idx]
    row_i = np.arange(len(te_idx))
    p_champ = p_te[row_i, champ_a]
    y_champ = y_te[row_i, champ_a]
    hc_champ = hc_score[row_i, champ_a]
    res_net_ch = _evaluate_predictions("OpponentWaitNet on champ_act", y_champ, p_champ, is_prob=True)
    res_hc_ch = _evaluate_predictions("Handcrafted on champ_act", y_champ, hc_champ, is_prob=False)

    # Also check threat-only subset (any opp ready / bean / >=2 melds / hot)
    os_te = raw["opp_sum"][te_idx].astype(np.float32)
    or_te = raw["opp_ready"][te_idx]
    any_threat = (
        (raw["is_hot"][te_idx] > 0)
        | ((or_te != 0) | (os_te[:, :, 10] > 0.5)).any(axis=1)
        | (os_te[:, :, 4:7].sum(axis=-1) > 0.01).any(axis=1)
        | (np.round(os_te[:, :, 8] * 4.0) >= 1.5).any(axis=1)
    )
    l_thr = l_te & any_threat[:, None]
    res_net_thr = _evaluate_predictions("OpponentWaitNet (Threat-Only)", y_te[l_thr], p_te[l_thr], is_prob=True)
    res_hc_thr = _evaluate_predictions("Handcrafted (Threat-Only)", y_te[l_thr], hc_score[l_thr], is_prob=False)

    report = {
        "best_epoch": best_ep,
        "params": n_params,
        "test_bce": te_bce,
        "all_legal_net": res_net,
        "all_legal_hc": res_hc,
        "champ_act_net": res_net_ch,
        "champ_act_hc": res_hc_ch,
        "threat_net": res_net_thr,
        "threat_hc": res_hc_thr,
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# OpponentWaitNet vs Handcrafted Danger — Sealed Test Evaluation (2,000 Unseen Games)",
        "",
        f"- Model params: `{n_params:,}` | Best epoch: `{best_ep}` | Test BCE: `{te_bce:.5f}`",
        "",
        "## 1. Headline ROC-AUC & PR-AUC Comparison",
        "",
        "| Eval Slice | Model | Base Ron% | ROC-AUC | PR-AUC (AP) | Top-0.25% Prec (Lift) | Top-0.5% Prec | Top-1% Prec | Top-2% Prec | Top-5% Prec |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in (res_net, res_hc, res_net_thr, res_hc_thr, res_net_ch, res_hc_ch):
        tk = r["topk"]
        lines.append(
            f"| `{r['name']}` | — | {100*r['base_ron_rate']:.2f}% | **{r['roc_auc']:.4f}** | **{r['pr_auc']:.4f}** | "
            f"{100*tk['top_0.25%']['precision']:.1f}% ({tk['top_0.25%']['lift']:.1f}×) | "
            f"{100*tk['top_0.5%']['precision']:.1f}% | {100*tk['top_1%']['precision']:.1f}% | "
            f"{100*tk['top_2%']['precision']:.1f}% | {100*tk['top_5%']['precision']:.1f}% |"
        )

    lines += [
        "",
        "## 2. Calibration Table — `OpponentWaitNet` on All Legal Discards (Test)",
        "",
        "| Predicted P(Ron) Bucket | Count | Mean Pred | Actual Ron% |",
        "|---|---:|---:|---:|",
    ]
    for bk, st in res_net["calibration"].items():
        lines.append(f"| `{bk}` | {st['n']:,} | {100*st['pred_mean']:.2f}% | **{100*st['true_rate']:.2f}%** |")

    lines += [
        "",
        "## 3. Calibration Table — `OpponentWaitNet` on Champion's Actual Discard (`champ_act`, Test)",
        "",
        "| Predicted P(Ron) Bucket | Count | Mean Pred | Actual Ron% |",
        "|---|---:|---:|---:|",
    ]
    for bk, st in res_net_ch["calibration"].items():
        lines.append(f"| `{bk}` | {st['n']:,} | {100*st['pred_mean']:.2f}% | **{100*st['true_rate']:.2f}%** |")

    md = "\n".join(lines) + "\n"
    (out_dir / "eval_report.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
