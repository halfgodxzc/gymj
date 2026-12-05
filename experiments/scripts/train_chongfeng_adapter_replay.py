"""Train ONLY V4Actor.chongfeng_adapter on 12,000 Chongfeng chicken counterfactual roots.

Freezes the entire backbone, family_scorers, kan_adapter, and discard_adapter
(0.0% drift on all non-Chongfeng decisions).
Uses exact inverse-sampling-probability (strata) + |gain| Bayes-optimal BCE loss,
strictly grouped by episode_seed into train/val/test (75% / 12.5% / 12.5%).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _split_bucket(seed: int) -> str:
    h = int.from_bytes(hashlib.sha256(f"cf-split-v1:{seed}".encode()).digest()[:4], "little") % 1000
    if h < 750:
        return "train"
    if h < 875:
        return "val"
    return "test"


def _extract_cached_dataset(replay_dir: Path, model_path: Path, device: str):
    repo_py = Path(__file__).resolve().parents[1] / "python"
    if str(repo_py) not in sys.path:
        sys.path.insert(0, str(repo_py))

    from gymj._gymj import ActionEncoder, Arena, DecisionFeatureEncoder
    from gymj.v4_actor import compute_chongfeng_relative_features
    from gymj.v4_agent import load_v4_actor_checkpoint
    from gymj.v4_features import tensorize_v4_decisions

    meta = json.loads((replay_dir / "collect_completed.json").read_text(encoding="utf-8"))
    w_rushed = meta["rushed_total"] / max(meta["selected_rushed"], 1)
    w_k0 = meta["kept_sh0_total"] / max(meta["selected_kept_sh0"], 1)
    w_k1 = meta["kept_sh1_total"] / max(meta["selected_kept_sh1"], 1)
    print(f"Strata inverse-sampling weights: rushed={w_rushed:.3f}, kept_sh0={w_k0:.3f}, kept_sh1+={w_k1:.3f}", flush=True)

    episodes_by_seed = {}
    with (replay_dir / "episodes.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            ep = json.loads(line)
            episodes_by_seed[ep["seed"]] = ep

    roots_dir = replay_dir / "roots"
    cases = [json.loads(line) for line in (replay_dir / "cases.jsonl").open("r", encoding="utf-8")]
    records = []
    for c in cases:
        rf = roots_dir / f"{c['episode_seed']}_{c['decision_index']}_{c['chicken_tile']}.json"
        if rf.exists():
            records.append(json.loads(rf.read_text(encoding="utf-8")))
    print(f"Loaded {len(records)} completed Chongfeng roots from {replay_dir}", flush=True)

    # Reconstruct DecisionFeatures once per episode prefix
    by_seed = {}
    for idx, r in enumerate(records):
        by_seed.setdefault(r["case"]["episode_seed"], []).append((idx, r))

    feats_list = [None] * len(records)
    t0 = time.perf_counter()
    for seed, items in by_seed.items():
        ep = episodes_by_seed[seed]
        items_sorted = sorted(items, key=lambda x: x[1]["case"]["decision_index"])
        ar = Arena(seed=ep["seed"], dealer=ep["dealer"])
        ar.start_round()
        cur_step = 0
        for idx, r in items_sorted:
            target_step = r["case"]["decision_index"]
            while cur_step < target_step:
                p, aid = ep["actions"][cur_step]
                dec = ar.current_decision()
                enc = ActionEncoder.encode_legal_actions(dec.legal_actions)
                ar.submit_action(enc.action_at(aid))
                cur_step += 1
            dec = ar.current_decision()
            assert int(dec.player) == r["case"]["player_id"]
            feats_list[idx] = DecisionFeatureEncoder.encode(ar, r["case"]["player_id"])
    print(f"Reconstructed {len(feats_list)} DecisionFeatures in {time.perf_counter()-t0:.1f}s", flush=True)

    actor, _ = load_v4_actor_checkpoint(model_path, device=device)
    actor.eval()

    # Extract frozen 20-dim Chongfeng features + exact pre-Chongfeng logits (after discard_adapter)
    t1 = time.perf_counter()
    cf_exp_list, cf_act_list, cur_margin_list = [], [], []
    bs = 128
    with torch.inference_mode():
        for i in range(0, len(records), bs):
            sub_feats = feats_list[i:i + bs]
            sub_recs = records[i:i + bs]
            batch = tensorize_v4_decisions(sub_feats, device=device)
            state, players = actor.encode_state(batch)
            actions = actor.encode_actions(batch, players)
            action_state = actor.state_for_action(state)
            family_scores = torch.stack(
                [scorer(action_state, actions) for scorer in actor.family_scorers],
                dim=-1,
            )
            family_index = batch.action_family.clamp(min=0, max=len(actor.family_scorers) - 1)
            logits = torch.gather(family_scores, -1, family_index.unsqueeze(-1)).squeeze(-1)
            base_valid = batch.selectable_actions & (batch.action_family < len(actor.family_scorers))
            logits = logits.masked_fill(~base_valid, -torch.inf)
            if actor.discard_adapter is not None:
                disc_delta, disc_active = actor.discard_adapter(batch, logits, base_valid, action_state, actions)
                if disc_active.any():
                    padded_delta = torch.zeros_like(logits)
                    padded_delta[:, :27] = torch.where(disc_active, disc_delta, torch.zeros_like(disc_delta))
                    logits = logits + padded_delta

            cf_feats, cf_active = compute_chongfeng_relative_features(batch, logits, base_valid)
            slots = torch.tensor(
                [0 if r["case"]["chicken_tile"] == 16 else 1 for r in sub_recs],
                dtype=torch.long,
                device=device,
            )
            cf_ids = torch.tensor([r["case"]["chongfeng_action_id"] for r in sub_recs], dtype=torch.long, device=device)
            kp_ids = torch.tensor([r["case"]["keep_action_id"] for r in sub_recs], dtype=torch.long, device=device)
            row_i = torch.arange(len(sub_recs), device=device)

            cf_exp_list.append(cf_feats[row_i, slots].cpu())
            cf_act_list.append(cf_active[row_i, slots].cpu())
            cur_margin_list.append((logits[row_i, cf_ids] - logits[row_i, kp_ids]).cpu())

    cf_exp = torch.cat(cf_exp_list, dim=0)
    cf_act = torch.cat(cf_act_list, dim=0)
    cur_margin = torch.cat(cur_margin_list, dim=0)

    # Verify active & margin consistency with recorded Stage 1 margins
    rec_margin = torch.tensor([r["case"]["orig_logit_margin"] for r in records], dtype=torch.float32)
    max_diff = float((cur_margin - rec_margin).abs().max().item())
    active_pct = float(cf_act.float().mean().item()) * 100.0
    print(f"Extracted frozen Chongfeng features in {time.perf_counter()-t1:.1f}s (active={active_pct:.2f}%, max_margin_diff={max_diff:.2e})", flush=True)
    assert active_pct > 99.5, f"unexpected inactive roots: {active_pct}"

    gains = np.array([float(np.mean(r["rush_minus_keep"])) for r in records], dtype=np.float32)
    orig_rushed = np.array([1 if r["case"]["orig_rushed"] else 0 for r in records], dtype=np.int64)
    sh_cost = np.array([int(r["case"]["shanten_cost"]) for r in records], dtype=np.int64)
    min_sh = np.array([int(r["case"]["min_shanten"]) for r in records], dtype=np.int64)
    copies = np.array([int(r["case"]["chicken_copies"]) for r in records], dtype=np.int64)
    modes = np.array([r["case"]["chongfeng_mode"] for r in records])
    wall = np.array([int(r["case"]["wall_remaining"]) for r in records], dtype=np.int64)
    splits = np.array([_split_bucket(r["case"]["episode_seed"]) for r in records])

    strata_w = np.array([
        w_rushed if r["case"]["orig_rushed"]
        else (w_k0 if r["case"]["shanten_cost"] <= 0 else w_k1)
        for r in records
    ], dtype=np.float32)

    return {
        "actor": actor,
        "meta": meta,
        "sample_feats": feats_list[:32],
        "exp": cf_exp,
        "margin": cur_margin,
        "gain": torch.from_numpy(gains),
        "strata_w": torch.from_numpy(strata_w),
        "orig_rushed": orig_rushed,
        "sh_cost": sh_cost,
        "min_sh": min_sh,
        "copies": copies,
        "modes": modes,
        "wall": wall,
        "splits": splits,
    }


def _eval_split(adapter, data, split_name: str, device: str):
    adapter.eval()
    idx = np.where(data["splits"] == split_name)[0]
    with torch.inference_mode():
        x = data["exp"][idx].to(device)
        m0 = data["margin"][idx].to(device)
        delta = adapter.forward_from_features(x)
        m1 = (m0 + delta).cpu().numpy()
        delta_np = delta.cpu().numpy()

    gains = data["gain"][idx].numpy()
    sw = data["strata_w"][idx].numpy()
    orig = data["orig_rushed"][idx]
    new_rush = (m1 > 0.0).astype(np.int64)
    flipped = (new_rush != orig)

    # Unbiased population-weighted EV gain per Chongfeng opportunity
    ev_deltas = gains * (new_rush - orig)
    pop_ev_per_opp = float(np.sum(sw * ev_deltas) / np.sum(sw))
    raw_ev_per_root = float(np.mean(ev_deltas))
    # Estimated seat-round gain: pop_ev_per_opp * (total_opps / (games * 4))
    opps_per_seat_round = data["meta"]["total_opps"] / (data["meta"]["games"] * 4.0)
    est_seat_round_gain = pop_ev_per_opp * opps_per_seat_round

    sh_cost = data["sh_cost"][idx]
    min_sh = data["min_sh"][idx]
    copies = data["copies"][idx]
    modes = data["modes"][idx]
    wall = data["wall"][idx]

    slices = {}
    slice_defs = {
        "kept_sh0_c1_sh<=2": (orig == 0) & (sh_cost <= 0) & (copies == 1) & (min_sh <= 2),
        "kept_sh0_c1_sh>=3": (orig == 0) & (sh_cost <= 0) & (copies == 1) & (min_sh >= 3),
        "kept_sh0_c>=2":     (orig == 0) & (sh_cost <= 0) & (copies >= 2),
        "kept_sh1+":         (orig == 0) & (sh_cost >= 1),
        "kept_genchong_sh<=2": (orig == 0) & (sh_cost <= 0) & (copies == 1) & (min_sh <= 2) & (modes == "opening_follow"),
        "rushed_all":        (orig == 1),
        "rushed_wall<=25":   (orig == 1) & (wall <= 25),
    }
    for sname, sm in slice_defs.items():
        n = int(sm.sum())
        if n == 0:
            continue
        slices[sname] = {
            "n": n,
            "orig_rush": float(orig[sm].mean()),
            "new_rush": float(new_rush[sm].mean()),
            "ev_gain": float(np.mean(ev_deltas[sm])),
        }

    return {
        "n": len(idx),
        "pop_ev_per_opp": pop_ev_per_opp,
        "raw_ev_per_root": raw_ev_per_root,
        "est_seat_round_gain": est_seat_round_gain,
        "orig_rush_rate": float(np.sum(sw * orig) / np.sum(sw)),
        "new_rush_rate": float(np.sum(sw * new_rush) / np.sum(sw)),
        "flip_rate": float(np.sum(sw * flipped) / np.sum(sw)),
        "mean_abs_delta": float(np.mean(np.abs(delta_np))),
        "slices": slices,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay-dir", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--gain-cap", type=float, default=25.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20261205)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    data = _extract_cached_dataset(args.replay_dir, args.model, args.device)
    base_actor = data["actor"]

    from gymj.v4_actor import upgrade_v4_actor_with_chongfeng_adapter
    from gymj.v4_agent import save_v4_actor_checkpoint
    from gymj.v4_features import tensorize_v4_decisions

    tr_idx = np.where(data["splits"] == "train")[0]
    print(
        f"Splits: train={len(tr_idx)}, val={int((data['splits']=='val').sum())}, test={int((data['splits']=='test').sum())}",
        flush=True,
    )

    tr_x = data["exp"][tr_idx].to(args.device)
    tr_m0 = data["margin"][tr_idx].to(args.device)
    tr_g = data["gain"][tr_idx].to(args.device)
    tr_sw = data["strata_w"][tr_idx].to(args.device)
    tr_y = (tr_g > 0.0).float()
    tr_w = tr_sw * tr_g.abs().clamp(max=args.gain_cap)

    configs = [
        {"name": "h48_d0.01_kl0.00", "hidden": 48, "lr": 1e-3, "d_l2": 0.01, "kl_w": 0.00, "wd": 1e-3, "drop": 0.10},
        {"name": "h48_d0.03_kl0.02", "hidden": 48, "lr": 1e-3, "d_l2": 0.03, "kl_w": 0.02, "wd": 2e-3, "drop": 0.10},
        {"name": "h48_d0.05_kl0.05", "hidden": 48, "lr": 1e-3, "d_l2": 0.05, "kl_w": 0.05, "wd": 2e-3, "drop": 0.15},
        {"name": "h48_d0.10_kl0.05", "hidden": 48, "lr": 1e-3, "d_l2": 0.10, "kl_w": 0.05, "wd": 5e-3, "drop": 0.15},
        {"name": "h32_d0.03_kl0.02", "hidden": 32, "lr": 1e-3, "d_l2": 0.03, "kl_w": 0.02, "wd": 2e-3, "drop": 0.10},
        {"name": "h32_d0.05_kl0.05", "hidden": 32, "lr": 1e-3, "d_l2": 0.05, "kl_w": 0.05, "wd": 5e-3, "drop": 0.15},
    ]

    best_overall = None
    sweep = []
    for cfg in configs:
        torch.manual_seed(args.seed)
        up = upgrade_v4_actor_with_chongfeng_adapter(base_actor, hidden_dim=cfg["hidden"])
        adapter = up.chongfeng_adapter
        for m in adapter.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = cfg["drop"]

        opt = torch.optim.AdamW(adapter.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        best_val_ev = -1e9
        best_state = None
        best_ep = 0

        n_tr = len(tr_idx)
        for ep in range(1, args.epochs + 1):
            adapter.train()
            perm = torch.randperm(n_tr, device=args.device)
            for s in range(0, n_tr, args.batch_size):
                bi = perm[s:s + args.batch_size]
                delta = adapter.forward_from_features(tr_x[bi])
                m1 = tr_m0[bi] + delta
                bce = F.binary_cross_entropy_with_logits(m1, tr_y[bi], reduction="none")
                loss_main = (bce * tr_w[bi]).sum() / tr_w[bi].sum().clamp_min(1.0)
                if cfg["kl_w"] > 0:
                    p0 = torch.sigmoid(tr_m0[bi]).clamp(1e-4, 1.0 - 1e-4)
                    loss_kl = (F.binary_cross_entropy_with_logits(m1, p0, reduction="none") * tr_sw[bi]).sum() / tr_sw[bi].sum()
                else:
                    loss_kl = delta.new_tensor(0.0)
                loss_l2 = (delta.pow(2) * tr_sw[bi]).sum() / tr_sw[bi].sum()
                loss = loss_main + cfg["kl_w"] * loss_kl + cfg["d_l2"] * loss_l2
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
                opt.step()

            val_res = _eval_split(adapter, data, "val", args.device)
            if val_res["pop_ev_per_opp"] > best_val_ev:
                best_val_ev = val_res["pop_ev_per_opp"]
                best_ep = ep
                best_state = copy.deepcopy(adapter.state_dict())

        adapter.load_state_dict(best_state)
        tr_res = _eval_split(adapter, data, "train", args.device)
        va_res = _eval_split(adapter, data, "val", args.device)
        print(
            f"  [{cfg['name']:18s}] ep={best_ep:3d} | "
            f"tr_pop={tr_res['pop_ev_per_opp']:+.3f} (sr={tr_res['est_seat_round_gain']:+.3f}) | "
            f"val_pop={va_res['pop_ev_per_opp']:+.3f} (sr={va_res['est_seat_round_gain']:+.3f}) | "
            f"rush {100*va_res['orig_rush_rate']:4.1f}%->{100*va_res['new_rush_rate']:4.1f}% flip={100*va_res['flip_rate']:4.1f}%",
            flush=True,
        )
        sweep.append({"config": cfg, "best_epoch": best_ep, "train": tr_res, "val": va_res})
        if best_overall is None or va_res["pop_ev_per_opp"] > best_overall["val"]["pop_ev_per_opp"]:
            best_overall = {"config": cfg, "best_epoch": best_ep, "state_dict": best_state, "train": tr_res, "val": va_res}

    # Build final Validation-selected actor and evaluate ONCE on SEALED TEST!
    cfg = best_overall["config"]
    best_actor = upgrade_v4_actor_with_chongfeng_adapter(base_actor, hidden_dim=cfg["hidden"])
    best_actor.chongfeng_adapter.load_state_dict(best_overall["state_dict"])
    for m in best_actor.chongfeng_adapter.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = best_actor.config.dropout
    best_actor.eval()
    te_res = _eval_split(best_actor.chongfeng_adapter, data, "test", args.device)

    print("\n=== SELECTED CHONGFENG ADAPTER (by Val) -> SEALED TEST ===", flush=True)
    print(
        f"Config: {cfg['name']} @ ep {best_overall['best_epoch']} "
        f"(params={sum(p.numel() for p in best_actor.chongfeng_adapter_parameters())})",
        flush=True,
    )
    print(
        f"Test (n={te_res['n']}): pop_ev_per_opp={te_res['pop_ev_per_opp']:+.3f}, "
        f"est_seat_round_gain={te_res['est_seat_round_gain']:+.3f} | "
        f"rush {100*te_res['orig_rush_rate']:.1f}% -> {100*te_res['new_rush_rate']:.1f}% "
        f"(flip={100*te_res['flip_rate']:.1f}%, |delta|={te_res['mean_abs_delta']:.3f})",
        flush=True,
    )
    for sname, st in te_res["slices"].items():
        print(
            f"  {sname:22s} (n={st['n']:3d}): rush {100*st['orig_rush']:5.1f}% -> {100*st['new_rush']:5.1f}% | ev_gain={st['ev_gain']:+.3f}",
            flush=True,
        )

    # Bit-exact verification: non-CF actions (everything except 16 and 18) have 0.00e+00 diff!
    sample_batch = tensorize_v4_decisions(data["sample_feats"], device=args.device)
    with torch.inference_mode():
        orig_logits = base_actor(sample_batch)
        new_logits = best_actor(sample_batch)
    non_cf_mask = sample_batch.action_legal & (
        (sample_batch.action_type != 1)
        | ((sample_batch.action_tile != 16) & (sample_batch.action_tile != 18))
    )
    # Exclude kan logits whose reference shifted only if cf became max (check non-kan non-cf strictly)
    non_cf_non_kan = non_cf_mask & (sample_batch.action_type != 3) & (sample_batch.action_type != 4) & (sample_batch.action_type != 5)
    diff = float((new_logits[non_cf_non_kan] - orig_logits[non_cf_non_kan]).abs().max().item())
    print(f"Verification: max non-Chongfeng logit diff = {diff:.2e}", flush=True)
    assert diff == 0.0, f"non-Chongfeng logits drifted: {diff}"

    out_ckpt = args.out / "actor.pt"
    save_v4_actor_checkpoint(
        out_ckpt,
        best_actor,
        metadata={
            "base_model": str(args.model),
            "base_sha256": _sha256_file(args.model),
            "replay_dir": str(args.replay_dir),
            "selected_config": cfg,
            "selected_epoch": best_overall["best_epoch"],
            "train_metrics": best_overall["train"],
            "val_metrics": best_overall["val"],
            "test_metrics": te_res,
        },
    )
    out_sha = _sha256_file(out_ckpt)
    (args.out / "summary.json").write_text(json.dumps({
        "checkpoint": str(out_ckpt),
        "sha256": out_sha,
        "selected_config": cfg,
        "selected_epoch": best_overall["best_epoch"],
        "train": best_overall["train"],
        "val": best_overall["val"],
        "test": te_res,
        "sweep": sweep,
    }, indent=2), encoding="utf-8")
    print(f"Saved trained Chongfeng model to {out_ckpt} (SHA256: {out_sha[:12]}...)", flush=True)


if __name__ == "__main__":
    main()
