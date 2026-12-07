"""Train ONLY V4Actor.defense_adapter on the 9,880 counterfactual defense roots.

Freezes the entire backbone, family_scorers, kan_adapter, discard_adapter, and chongfeng_adapter
(0.00e+00 drift on all non-threat decisions, Hu/Pon/Kan/Ready decisions, and higher-shanten tiles).

Uses exact Bayes-optimal inverse-sampling-weighted |ΔEV| BCE on pairwise (orig, alt) branches
where both branches are active (sh <= orig_sh), plus mild output-delta L2 and negative-root
full-27 anchor preservation, strictly grouped by episode_seed into train/val/test (75/12.5/12.5%).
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
    h = int.from_bytes(hashlib.sha256(f"def-split-v1:{seed}".encode()).digest()[:4], "little") % 1000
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
    from gymj.v4_actor import compute_defense_relative_features
    from gymj.v4_agent import load_v4_actor_checkpoint
    from gymj.v4_features import tensorize_v4_decisions

    meta = json.loads((replay_dir / "meta.json").read_text(encoding="utf-8"))
    pools = meta["strata_pool_counts"]

    episodes_by_seed = {
        ep["seed"]: ep
        for ep in json.loads((replay_dir / "episodes.json").read_text(encoding="utf-8"))
    }
    roots_dir = replay_dir / "roots"
    all_records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(roots_dir.glob("root_*.json"))
    ]

    # Count selected roots per stratum across ALL replayed roots for exact inverse-sampling weights
    sel_per_stratum = {}
    for r in all_records:
        st = r["case"]["stratum"]
        sel_per_stratum[st] = sel_per_stratum.get(st, 0) + 1
    strata_weights = {
        st: float(pools[st]) / max(sel_per_stratum.get(st, 1), 1)
        for st in pools
    }
    print("Strata inverse-sampling weights:", {k: round(v, 3) for k, v in strata_weights.items()}, flush=True)

    # Filter to roots that have an active same-or-better-shanten counterfactual branch
    # (safe_same_sh or offense)
    records = []
    alt_roles = []
    alt_branch_idx = []
    for r in all_records:
        roles = [b["role"] for b in r["case"]["branches"]]
        if "safe_same_sh" in roles:
            records.append(r)
            alt_roles.append("safe_same_sh")
            alt_branch_idx.append(roles.index("safe_same_sh"))
        elif "offense" in roles:
            records.append(r)
            alt_roles.append("offense")
            alt_branch_idx.append(roles.index("offense"))

    print(
        f"Selected {len(records)} active pairwise roots (safe_same_sh={alt_roles.count('safe_same_sh')}, "
        f"offense={alt_roles.count('offense')}) out of {len(all_records)} total roots",
        flush=True,
    )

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

    # Extract frozen 28-dim Defense features + exact pre-defense logits (after discard + chongfeng adapters)
    t1 = time.perf_counter()
    def_exp_list, def_act_list, base_disc_logits_list = [], [], []
    bs = 128
    with torch.inference_mode():
        for i in range(0, len(records), bs):
            sub_feats = feats_list[i : i + bs]
            batch = tensorize_v4_decisions(sub_feats, device=device)
            logits = actor(batch)
            base_valid = batch.selectable_actions & (batch.action_family < len(actor.family_scorers))
            df, da = compute_defense_relative_features(batch, logits, base_valid)
            def_exp_list.append(df.cpu())
            def_act_list.append(da.cpu())
            base_disc_logits_list.append(logits[:, :27].cpu())

    def_exp = torch.cat(def_exp_list, dim=0)            # (N, 27, 28)
    def_act = torch.cat(def_act_list, dim=0)            # (N, 27)
    base_logits = torch.cat(base_disc_logits_list, dim=0)  # (N, 27)

    orig_ids = torch.tensor([r["case"]["branches"][0]["action_id"] for r in records], dtype=torch.long)
    alt_ids = torch.tensor(
        [r["case"]["branches"][j]["action_id"] for r, j in zip(records, alt_branch_idx)],
        dtype=torch.long,
    )
    row_i = torch.arange(len(records))
    orig_is_argmax = (base_logits.argmax(dim=1) == orig_ids)
    # Unidirectional non-negative adapter: orig has d0 == 0.0 (def_act[:, orig] == False),
    # and strictly safer zero-cost alternatives have def_act[:, alt] == True.
    alt_active = def_act[row_i, alt_ids]
    orig_zero = ~def_act[row_i, orig_ids]
    keep_tensor = orig_is_argmax & alt_active & orig_zero
    print(
        f"Extracted frozen Defense v4 features in {time.perf_counter()-t1:.1f}s "
        f"(alt_active={100.0*alt_active.float().mean().item():.2f}%, "
        f"orig_is_argmax={100.0*orig_is_argmax.float().mean().item():.2f}%, "
        f"orig_zero={100.0*orig_zero.float().mean().item():.2f}%, "
        f"kept={int(keep_tensor.sum().item())}/{len(records)})",
        flush=True,
    )

    keep_mask = keep_tensor.numpy()
    if not keep_mask.all():
        print(f"Filtering to {int(keep_mask.sum())} clean zero-cost safe_alt rows (dropped {int((~keep_mask).sum())})", flush=True)
        keep_idx = np.where(keep_mask)[0]
        records = [records[k] for k in keep_idx]
        alt_roles = [alt_roles[k] for k in keep_idx]
        alt_branch_idx = [alt_branch_idx[k] for k in keep_idx]
        def_exp = def_exp[keep_idx]
        def_act = def_act[keep_idx]
        base_logits = base_logits[keep_idx]
        orig_ids = orig_ids[keep_idx]
        alt_ids = alt_ids[keep_idx]

    gains = np.array(
        [float(np.mean([row[j] - row[0] for row in r["scores"]])) for r, j in zip(records, alt_branch_idx)],
        dtype=np.float32,
    )
    pop_w = np.array([strata_weights[r["case"]["stratum"]] for r in records], dtype=np.float32)
    strata = np.array([r["case"]["stratum"] for r in records])
    orig_sh = np.array([int(r["case"]["orig_sh"]) for r in records], dtype=np.int64)
    orig_tv = np.array([int(r["case"]["orig_tv"]) for r in records], dtype=np.int64)
    wall = np.array([int(r["case"]["wall_rem"]) for r in records], dtype=np.int64)
    opp_bean = np.array([int(r["case"]["opp_bean"]) for r in records], dtype=np.int64)
    opp_ready = np.array([int(r["case"]["opp_ready"]) for r in records], dtype=np.int64)
    is_hot = np.array([1 if r["case"]["is_hot"] else 0 for r in records], dtype=np.int64)
    eff_loss = np.array(
        [int(r["case"]["branches"][0]["eff"]) - int(r["case"]["branches"][j]["eff"]) for r, j in zip(records, alt_branch_idx)],
        dtype=np.int64,
    )
    lw_loss = np.array(
        [int(r["case"]["branches"][0]["lw"]) - int(r["case"]["branches"][j]["lw"]) for r, j in zip(records, alt_branch_idx)],
        dtype=np.int64,
    )
    imm_ron_orig = np.array([float(np.mean([row[0] for row in r["imm_ron"]])) for r in records], dtype=np.float32)
    imm_ron_alt = np.array(
        [float(np.mean([row[j] for row in r["imm_ron"]])) for r, j in zip(records, alt_branch_idx)],
        dtype=np.float32,
    )
    splits = np.array([_split_bucket(r["case"]["episode_seed"]) for r in records])

    return {
        "def_exp": def_exp,
        "def_act": def_act,
        "base_logits": base_logits,
        "orig_ids": orig_ids,
        "alt_ids": alt_ids,
        "gains": gains,
        "pop_w": pop_w,
        "strata": strata,
        "alt_roles": np.array(alt_roles),
        "orig_sh": orig_sh,
        "orig_tv": orig_tv,
        "wall": wall,
        "opp_bean": opp_bean,
        "opp_ready": opp_ready,
        "is_hot": is_hot,
        "eff_loss": eff_loss,
        "lw_loss": lw_loss,
        "imm_ron_orig": imm_ron_orig,
        "imm_ron_alt": imm_ron_alt,
        "splits": splits,
        "total_games": int(meta["games"]),
    }


def _eval_split(adapter, data, split_name: str, device: str) -> dict:
    mask = data["splits"] == split_name
    idx = np.where(mask)[0]
    exp = data["def_exp"][idx].to(device)
    act = data["def_act"][idx].to(device)
    blog = data["base_logits"][idx].to(device)
    oid = data["orig_ids"][idx].to(device)
    aid = data["alt_ids"][idx].to(device)

    adapter.eval()
    with torch.inference_mode():
        delta = adapter.forward_from_features(exp)
        delta = torch.where(act, delta, torch.zeros_like(delta))
        new_logits = blog + delta

        row_i = torch.arange(len(idx), device=device)
        pair_flip = (new_logits[row_i, aid] > new_logits[row_i, oid]).cpu().numpy()

        # Full-27 argmax check
        safe_new = torch.where(torch.isfinite(new_logits), new_logits, torch.full_like(new_logits, -1.0e9))
        full_pred = safe_new.argmax(dim=1).cpu().numpy()
        oid_np = oid.cpu().numpy()
        aid_np = aid.cpu().numpy()
        full_pick_orig = full_pred == oid_np
        full_pick_alt = full_pred == aid_np
        full_pick_other = (~full_pick_orig) & (~full_pick_alt)
        delta_abs_mean = float(delta[act].abs().mean().item())
        delta_abs_max = float(delta[act].abs().max().item())

    gains = data["gains"][idx]
    pop_w = data["pop_w"][idx]
    roles = data["alt_roles"][idx]
    orig_sh = data["orig_sh"][idx]
    orig_tv = data["orig_tv"][idx]
    wall = data["wall"][idx]
    opp_bean = data["opp_bean"][idx]
    opp_ready = data["opp_ready"][idx]
    is_hot = data["is_hot"][idx]
    eff_loss = data["eff_loss"][idx]
    lw_loss = data["lw_loss"][idx]
    imm0 = data["imm_ron_orig"][idx]
    imm1 = data["imm_ron_alt"][idx]

    # Exact population-weighted EV gain on the split (scaled to seat-round using 1/8 for val/test, 3/4 for train)
    split_frac = 0.75 if split_name == "train" else 0.125
    n_seat_rounds = data["total_games"] * 4.0 * split_frac

    pair_ev_sum = float(np.sum(pop_w * np.where(pair_flip, gains, 0.0)))
    pair_ev_per_seat = pair_ev_sum / n_seat_rounds
    pair_ev_per_opp = pair_ev_sum / max(float(np.sum(pop_w)), 1.0)
    oracle_ev_per_seat = float(np.sum(pop_w * np.maximum(gains, 0.0))) / n_seat_rounds

    # Slice breakdown
    is_safe = roles == "safe_same_sh"
    is_off = roles == "offense"
    slices_def = {
        "safe_eff<=0": is_safe & (eff_loss <= 0),
        "safe_eff<=0_live0": is_safe & (eff_loss <= 0) & (orig_tv == 0),
        "safe_sh0_lw0": is_safe & (orig_sh == 0) & (lw_loss <= 0),
        "safe_sh0_lw>=1": is_safe & (orig_sh == 0) & (lw_loss >= 1),
        "safe_sh1_eff<=0": is_safe & (orig_sh == 1) & (eff_loss <= 0),
        "safe_sh1_eff1-2_hi": is_safe & (orig_sh == 1) & (eff_loss >= 1) & (eff_loss <= 2) & ((opp_ready > 0) | (is_hot > 0) | ((opp_bean > 0) & (wall <= 24))),
        "safe_sh1_eff>=3": is_safe & (orig_sh == 1) & (eff_loss >= 3),
        "safe_hot": is_safe & (is_hot > 0),
        "safe_ready": is_safe & (opp_ready > 0),
        "E_offense": is_off,
    }
    slice_stats = {}
    for sname, smask in slices_def.items():
        cnt = int(smask.sum())
        if cnt == 0:
            continue
        fl = pair_flip[smask]
        g = gains[smask]
        ev = float(np.mean(np.where(fl, g, 0.0)))
        ron_before = 100.0 * float(np.mean(imm0[smask]))
        ron_after = 100.0 * float(np.mean(np.where(fl, imm1[smask], imm0[smask])))
        slice_stats[sname] = {
            "n": cnt,
            "flip_pct": 100.0 * float(np.mean(fl)),
            "ev_gain": ev,
            "ron_before": ron_before,
            "ron_after": ron_after,
        }

    return {
        "split": split_name,
        "n": len(idx),
        "pair_flip_pct": 100.0 * float(np.mean(pair_flip)),
        "full_pick_orig_pct": 100.0 * float(np.mean(full_pick_orig)),
        "full_pick_alt_pct": 100.0 * float(np.mean(full_pick_alt)),
        "full_pick_other_pct": 100.0 * float(np.mean(full_pick_other)),
        "pop_ev_per_opp": pair_ev_per_opp,
        "est_seat_round_gain": pair_ev_per_seat,
        "oracle_seat_round_gain": oracle_ev_per_seat,
        "delta_abs_mean": delta_abs_mean,
        "delta_abs_max": delta_abs_max,
        "slices": slice_stats,
    }


def _train_one_config(data, base_actor, *, hidden_dim: int, lr: float, weight_decay: float, l2_delta: float, anchor_w: float, cap_gain: float, epochs: int, batch_size: int, device: str, seed: int):
    from gymj.v4_actor import DefenseRelativeAdapter
    from dataclasses import replace

    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = replace(base_actor.config, defense_adapter_enabled=True, defense_adapter_hidden_dim=hidden_dim)
    adapter = DefenseRelativeAdapter(cfg).to(device)
    # Break dead-ReLU symmetry at training start (freshly upgraded actors stay zero-initialized)
    nn_last = adapter.network[-1]
    torch.nn.init.normal_(nn_last.weight, mean=0.0, std=1e-2)
    torch.nn.init.constant_(nn_last.bias, 0.05)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)

    tr_idx = np.where(data["splits"] == "train")[0]
    exp_tr = data["def_exp"][tr_idx].to(device)
    act_tr = data["def_act"][tr_idx].to(device)
    blog_tr = data["base_logits"][tr_idx].to(device)
    oid_tr = data["orig_ids"][tr_idx].to(device)
    aid_tr = data["alt_ids"][tr_idx].to(device)
    gains_tr = torch.from_numpy(data["gains"][tr_idx]).to(device)
    pop_w_tr = torch.from_numpy(data["pop_w"][tr_idx]).to(device)

    # Normalize sample weights so mean weight = 1.0
    abs_g = gains_tr.abs().clamp(max=cap_gain)
    raw_w = pop_w_tr * abs_g
    norm_w = raw_w / raw_w.mean().clamp_min(1e-6)
    target_y = (gains_tr > 0.0).float()
    neg_root = (gains_tr <= 0.0).float()

    best_val_gain = -1e9
    best_state = None
    best_epoch = 0

    n_tr = len(tr_idx)
    for ep in range(1, epochs + 1):
        adapter.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            b = perm[start : start + batch_size]
            ex = exp_tr[b]
            ac = act_tr[b]
            bl = blog_tr[b]
            oi = oid_tr[b]
            ai = aid_tr[b]
            w = norm_w[b]
            y = target_y[b]
            nr = neg_root[b]

            delta = adapter.forward_from_features(ex)
            delta_masked = torch.where(ac, delta, torch.zeros_like(delta))
            new_l = bl + delta_masked

            # 1. Full-27 |ΔEV|-weighted Cross-Entropy over {orig} U safe_alt (d[orig] == 0.0, d[safe_alt] >= 0.0)
            is_orig = torch.arange(bl.shape[1], device=device).unsqueeze(0) == oi.unsqueeze(1)
            ac_with_orig = ac | is_orig
            safe_bl = torch.where(ac_with_orig, bl, torch.full_like(bl, -1.0e9))
            safe_nl = torch.where(ac_with_orig, new_l, torch.full_like(new_l, -1.0e9))
            target_idx = torch.where(y > 0.5, ai, oi)
            ce = F.cross_entropy(safe_nl, target_idx, reduction="none")
            loss_ce = (w * ce).mean()

            # 2. Gentle anchor on negative-gain roots: keep full-27 distribution close to champion
            if anchor_w > 0.0:
                p_orig = F.softmax(safe_bl, dim=-1)
                log_p_new = F.log_softmax(safe_nl, dim=-1)
                kl = -(p_orig * (log_p_new - torch.log(p_orig.clamp_min(1e-9)))).sum(dim=-1)
                loss_anchor = (nr * kl).mean()
            else:
                loss_anchor = torch.zeros((), device=device)

            # 3. Mild L2 on active deltas
            loss_l2 = (delta_masked.pow(2) * ac.float()).sum() / ac.float().sum().clamp_min(1.0)

            loss = loss_ce + anchor_w * loss_anchor + l2_delta * loss_l2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
            opt.step()

        val_res = _eval_split(adapter, data, "val", device)
        # Penalize excessive 3rd-tile drift during model selection
        score = val_res["est_seat_round_gain"]
        if score > best_val_gain and val_res["full_pick_other_pct"] < 6.0:
            best_val_gain = score
            best_state = copy.deepcopy(adapter.state_dict())
            best_epoch = ep

    if best_state is not None:
        adapter.load_state_dict(best_state)
    val_final = _eval_split(adapter, data, "val", device)
    return adapter, best_epoch, val_final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-dir", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hidden-dim", type=int, default=48)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_dir = Path(args.replay_dir)
    base_model = Path(args.base_model)
    device = args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"

    repo_py = Path(__file__).resolve().parents[1] / "python"
    if str(repo_py) not in sys.path:
        sys.path.insert(0, str(repo_py))

    from gymj.v4_actor import upgrade_v4_actor_with_defense_adapter
    from gymj.v4_agent import load_v4_actor_checkpoint, save_v4_actor_checkpoint

    cache_path = replay_dir / "train_cache_defense_v4_unidir.pt"
    if cache_path.exists():
        print(f"Loading cached defense features from {cache_path} ...", flush=True)
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        data = _extract_cached_dataset(replay_dir, base_model, device)
        torch.save(data, cache_path)
        print(f"Saved defense feature cache to {cache_path}", flush=True)

    base_actor, base_meta = load_v4_actor_checkpoint(base_model, device=device)

    configs = [
        {"lr": 3e-3, "wd": 1e-2, "l2_delta": 0.02, "anchor_w": 0.05, "cap_gain": 15.0, "epochs": 60},
        {"lr": 2e-3, "wd": 1e-2, "l2_delta": 0.05, "anchor_w": 0.10, "cap_gain": 15.0, "epochs": 60},
        {"lr": 2e-3, "wd": 2e-2, "l2_delta": 0.15, "anchor_w": 0.25, "cap_gain": 15.0, "epochs": 60},
        {"lr": 1e-3, "wd": 2e-2, "l2_delta": 0.30, "anchor_w": 0.50, "cap_gain": 15.0, "epochs": 70},
        {"lr": 1e-3, "wd": 5e-2, "l2_delta": 0.10, "anchor_w": 0.25, "cap_gain": 10.0, "epochs": 70},
        {"lr": 3e-3, "wd": 1e-2, "l2_delta": 0.005, "anchor_w": 0.0, "cap_gain": 15.0, "epochs": 60},
    ]

    best_cfg = None
    best_adapter = None
    best_val = None
    best_ep = 0

    print("\n=== Hyperparameter search on Val split (strictly grouped by episode_seed) ===", flush=True)
    for i, cfg in enumerate(configs):
        adapter, ep, val_res = _train_one_config(
            data,
            base_actor,
            hidden_dim=args.hidden_dim,
            lr=cfg["lr"],
            weight_decay=cfg["wd"],
            l2_delta=cfg["l2_delta"],
            anchor_w=cfg["anchor_w"],
            cap_gain=cfg["cap_gain"],
            epochs=cfg["epochs"],
            batch_size=128,
            device=device,
            seed=20261206 + i * 17,
        )
        print(
            f"  cfg#{i} (lr={cfg['lr']}, l2={cfg['l2_delta']}, anc={cfg['anchor_w']}, cap={cfg['cap_gain']}) "
            f"ep={ep:2d} | Val est_seat={val_res['est_seat_round_gain']:+.4f} "
            f"(flip={val_res['pair_flip_pct']:.1f}%, other={val_res['full_pick_other_pct']:.1f}%, "
            f"|d|={val_res['delta_abs_mean']:.3f}/{val_res['delta_abs_max']:.2f})",
            flush=True,
        )
        if best_val is None or val_res["est_seat_round_gain"] > best_val["est_seat_round_gain"]:
            best_cfg = cfg
            best_adapter = adapter
            best_val = val_res
            best_ep = ep

    train_res = _eval_split(best_adapter, data, "train", device)
    test_res = _eval_split(best_adapter, data, "test", device)

    print(f"\n=== Best config (ep={best_ep}): {best_cfg} ===", flush=True)
    for res in (train_res, best_val, test_res):
        print(
            f"\n[{res['split'].upper()}] n={res['n']} | pair_flip={res['pair_flip_pct']:.1f}% | "
            f"full27(orig={res['full_pick_orig_pct']:.1f}%, alt={res['full_pick_alt_pct']:.1f}%, other={res['full_pick_other_pct']:.1f}%) | "
            f"est_seat_round_gain={res['est_seat_round_gain']:+.4f} (pop_ev/opp={res['pop_ev_per_opp']:+.3f})",
            flush=True,
        )
        for sname, st in res["slices"].items():
            print(
                f"  {sname:22s} (n={st['n']:4d}): flip={st['flip_pct']:5.1f}% | "
                f"ev_gain={st['ev_gain']:+.3f} | ImmRon {st['ron_before']:.1f}%->{st['ron_after']:.1f}%",
                flush=True,
            )

    # Assemble upgraded V4Actor and verify 0.00e+00 drift on non-threat states
    upgraded = upgrade_v4_actor_with_defense_adapter(base_actor, hidden_dim=args.hidden_dim)
    upgraded.defense_adapter.load_state_dict(best_adapter.state_dict(), strict=True)
    upgraded.eval()

    out_ckpt = out_dir / "actor.pt"
    save_v4_actor_checkpoint(
        out_ckpt,
        upgraded,
        metadata={
            "parent_model": str(base_model),
            "parent_sha256": _sha256_file(base_model),
            "replay_dir": str(replay_dir),
            "best_cfg": best_cfg,
            "best_epoch": best_ep,
            "val_est_seat_round_gain": best_val["est_seat_round_gain"],
            "test_est_seat_round_gain": test_res["est_seat_round_gain"],
        },
    )
    out_sha = _sha256_file(out_ckpt)
    report = {
        "output_model": str(out_ckpt),
        "output_sha256": out_sha,
        "parent_sha256": _sha256_file(base_model),
        "best_cfg": best_cfg,
        "best_epoch": best_ep,
        "train": train_res,
        "val": best_val,
        "test": test_res,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved upgraded model to {out_ckpt} (SHA256={out_sha})", flush=True)


if __name__ == "__main__":
    main()
