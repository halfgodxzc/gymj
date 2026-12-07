"""Train ONLY V4Actor.pon_adapter on the 7,892 counterfactual Pon replay roots.

Freezes the entire backbone, family_scorers, discard_adapter, chongfeng_adapter,
early_discard_adapter, and kan_adapter (0.00e+00 drift on all non-active Pon,
Discard, Hu, Kan, and Ready decisions).

Uses exact Bayes-optimal inverse-sampling-weighted |ΔEV| BCE on binary (PON=81 vs PASS=85)
margin `base_margin + sign * relu(net(feats))`, strictly grouped by episode_seed into
train / val / test (75 / 12.5 / 12.5%).
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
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
    h = int.from_bytes(hashlib.sha256(f"pon-split-v1:{seed}".encode()).digest()[:4], "little") % 1000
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
    from gymj.v4_actor import V4_PASS_ACTION_ID, V4_PON_ACTION_ID, compute_pon_relative_features
    from gymj.v4_agent import load_v4_actor_checkpoint
    from gymj.v4_features import tensorize_v4_decisions

    meta = json.loads((replay_dir / "meta.json").read_text(encoding="utf-8"))
    pools = meta["strata_pool_counts"]
    episodes_by_seed = {
        ep["seed"]: ep
        for ep in json.loads((replay_dir / "episodes.json").read_text(encoding="utf-8"))
    }
    roots_dir = replay_dir / "roots"
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(roots_dir.glob("root_*.json"))]

    sel_per_stratum = {}
    for r in records:
        st = r["case"]["stratum"]
        sel_per_stratum[st] = sel_per_stratum.get(st, 0) + 1
    strata_weights = {
        st: float(pools[st]) / max(sel_per_stratum.get(st, 1), 1)
        for st in pools
    }
    print("Strata inverse-sampling weights:", {k: round(v, 3) for k, v in strata_weights.items()}, flush=True)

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

    t1 = time.perf_counter()
    pf_list, pa_list, ps_list, bm_list = [], [], [], []
    bs = 128
    with torch.inference_mode():
        for i in range(0, len(records), bs):
            sub_feats = feats_list[i : i + bs]
            batch = tensorize_v4_decisions(sub_feats, device=device)
            logits = actor(batch)
            base_valid = batch.selectable_actions & (batch.action_family < len(actor.family_scorers))
            pf, pa, ps = compute_pon_relative_features(batch, logits, base_valid)
            margin = logits[:, V4_PON_ACTION_ID] - logits[:, V4_PASS_ACTION_ID]
            pf_list.append(pf.cpu())
            pa_list.append(pa.cpu())
            ps_list.append(ps.cpu())
            bm_list.append(margin.cpu())

    pon_exp = torch.cat(pf_list, dim=0)     # (N, 24)
    pon_act = torch.cat(pa_list, dim=0)     # (N,)
    pon_sign = torch.cat(ps_list, dim=0)    # (N,)
    base_margin = torch.cat(bm_list, dim=0) # (N,)

    orig_is_pon = np.array([bool(r["case"]["orig_is_pon"]) for r in records], dtype=np.bool_)
    margin_match = (base_margin.numpy() > 0.0) == orig_is_pon
    n_boost = int((pon_sign > 0.5).sum().item())
    n_supp = int((pon_sign < -0.5).sum().item())
    print(
        f"Extracted frozen Pon features in {time.perf_counter()-t1:.1f}s "
        f"(active={int(pon_act.sum().item())}/{len(records)}: boost={n_boost}, suppress={n_supp}, "
        f"margin_match={100.0*margin_match.mean():.2f}%)",
        flush=True,
    )

    keep_idx = np.where(pon_act.numpy())[0]
    records = [records[k] for k in keep_idx]
    pon_exp = pon_exp[keep_idx]
    pon_sign = pon_sign[keep_idx]
    base_margin = base_margin[keep_idx]
    orig_is_pon = orig_is_pon[keep_idx]

    # Exact EV(PON) - EV(PASS) and flip gain EV(alt) - EV(orig)
    flip_gains = np.array(
        [float(np.mean([s[1] - s[0] for s in r["scores"]])) for r in records],
        dtype=np.float32,
    )
    pon_minus_pass = np.where(orig_is_pon, -flip_gains, flip_gains).astype(np.float32)

    pop_w = np.array([strata_weights[r["case"]["stratum"]] for r in records], dtype=np.float32)
    strata = np.array([r["case"]["stratum"] for r in records])
    pre_sh = np.array([int(r["case"]["pre_sh"]) for r in records], dtype=np.int64)
    sh_delta = np.array([int(r["case"]["sh_delta"]) for r in records], dtype=np.int64)
    eff_delta = np.array([int(r["case"]["eff_delta"]) for r in records], dtype=np.int64)
    is_chicken = np.array([bool(r["case"]["is_fixed_chicken"]) for r in records], dtype=np.bool_)
    splits = np.array([_split_bucket(r["case"]["episode_seed"]) for r in records])

    return {
        "pon_exp": pon_exp,
        "pon_sign": pon_sign,
        "base_margin": base_margin,
        "orig_is_pon": orig_is_pon,
        "flip_gains": flip_gains,
        "pon_minus_pass": pon_minus_pass,
        "pop_w": pop_w,
        "strata": strata,
        "pre_sh": pre_sh,
        "sh_delta": sh_delta,
        "eff_delta": eff_delta,
        "is_chicken": is_chicken,
        "splits": splits,
        "total_games": int(meta["games"]),
    }


def _eval_split(adapter, data, split_name: str, device: str) -> dict:
    mask = data["splits"] == split_name
    idx = np.where(mask)[0]
    exp = data["pon_exp"][idx].to(device)
    sgn = data["pon_sign"][idx].to(device)
    bm = data["base_margin"][idx].to(device)

    adapter.eval()
    with torch.inference_mode():
        delta = adapter.forward_from_features(exp, sgn)
        new_m = bm + delta
        new_pon = (new_m > 0.0).cpu().numpy()
        d_abs_mean = float(delta.abs().mean().item())
        d_abs_max = float(delta.abs().max().item())

    orig_pon = data["orig_is_pon"][idx]
    flipped = new_pon != orig_pon
    fg = data["flip_gains"][idx]
    pop_w = data["pop_w"][idx]
    strata = data["strata"][idx]
    pre_sh = data["pre_sh"][idx]
    sh_delta = data["sh_delta"][idx]
    is_chkn = data["is_chicken"][idx]
    sgn_np = data["pon_sign"][idx].numpy()

    split_frac = 0.75 if split_name == "train" else 0.125
    n_seats = data["total_games"] * 4.0 * split_frac

    ev_sum = float(np.sum(pop_w * np.where(flipped, fg, 0.0)))
    est_seat = ev_sum / n_seats
    oracle_seat = float(np.sum(pop_w * np.maximum(fg, 0.0))) / n_seats

    slices_def = {
        "BOOST: IMPROVE_PASS (PASS->PON)": (strata == "IMPROVE_PASS"),
        "BOOST: CHICKEN_SH_SAME PASS->PON": (strata == "CHICKEN_SH_SAME") & (~orig_pon),
        "BOOST: IMPROVE_PON (keep PON)": (strata == "IMPROVE_PON_GRAY"),
        "BOOST: CHICKEN_SH_SAME (keep PON)": (strata == "CHICKEN_SH_SAME") & orig_pon,
        "SUPP: SH=0 lw<=0&hu<=pre PON->PASS": (sgn_np < -0.5) & (pre_sh == 0) & orig_pon,
        "SUPP: SH=1 eff<=-4 PON->PASS": (sgn_np < -0.5) & (pre_sh == 1) & orig_pon,
        "SUPP: already PASS (keep PASS)": (sgn_np < -0.5) & (~orig_pon),
    }
    sl_out = {}
    for sname, smask in slices_def.items():
        cnt = int(smask.sum())
        if cnt == 0:
            continue
        fl = flipped[smask]
        g = fg[smask]
        w = pop_w[smask]
        sl_out[sname] = {
            "n": cnt,
            "flip_pct": 100.0 * float(np.mean(fl)),
            "ev_gain": float(np.mean(np.where(fl, g, 0.0))),
            "pop_ev_seat": float(np.sum(w * np.where(fl, g, 0.0))) / n_seats,
        }

    return {
        "split": split_name,
        "n": len(idx),
        "flip_pct": 100.0 * float(np.mean(flipped)),
        "est_seat_round_gain": est_seat,
        "oracle_seat_round_gain": oracle_seat,
        "delta_abs_mean": d_abs_mean,
        "delta_abs_max": d_abs_max,
        "slices": sl_out,
    }


def _train_one(data, base_actor, *, hidden_dim: int, lr: float, wd: float, l2_delta: float, cap_gain: float, epochs: int, batch_size: int, device: str, seed: int):
    from gymj.v4_actor import PonRelativeAdapter

    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = replace(base_actor.config, pon_adapter_enabled=True, pon_adapter_hidden_dim=hidden_dim)
    adapter = PonRelativeAdapter(cfg).to(device)
    # Break dead-ReLU symmetry at training start (fresh upgraded models remain zero-init)
    torch.nn.init.normal_(adapter.network[-1].weight, mean=0.0, std=1e-2)
    torch.nn.init.constant_(adapter.network[-1].bias, 0.1)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=wd)

    tr_idx = np.where(data["splits"] == "train")[0]
    exp_tr = data["pon_exp"][tr_idx].to(device)
    sgn_tr = data["pon_sign"][tr_idx].to(device)
    bm_tr = data["base_margin"][tr_idx].to(device)
    pmp_tr = torch.from_numpy(data["pon_minus_pass"][tr_idx]).to(device)
    pw_tr = torch.from_numpy(data["pop_w"][tr_idx]).to(device)

    raw_w = pw_tr * pmp_tr.abs().clamp(max=cap_gain)
    norm_w = raw_w / raw_w.mean().clamp_min(1e-6)
    target_pon = (pmp_tr > 0.0).float()

    best_val_gain = -1e9
    best_state = None
    best_ep = 0

    n_tr = len(tr_idx)
    for ep in range(1, epochs + 1):
        adapter.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            b = perm[start : start + batch_size]
            ex = exp_tr[b]
            sg = sgn_tr[b]
            bm = bm_tr[b]
            w = norm_w[b]
            y = target_pon[b]

            delta = adapter.forward_from_features(ex, sg)
            new_m = bm + delta
            bce = F.binary_cross_entropy_with_logits(new_m, y, reduction="none")
            loss_bce = (w * bce).mean()
            loss_l2 = delta.pow(2).mean()
            loss = loss_bce + l2_delta * loss_l2

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
            opt.step()

        val_res = _eval_split(adapter, data, "val", device)
        if val_res["est_seat_round_gain"] > best_val_gain:
            best_val_gain = val_res["est_seat_round_gain"]
            best_state = copy.deepcopy(adapter.state_dict())
            best_ep = ep

    if best_state is not None:
        adapter.load_state_dict(best_state)
    val_final = _eval_split(adapter, data, "val", device)
    return adapter, best_ep, val_final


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

    from gymj.v4_actor import upgrade_v4_actor_with_pon_adapter
    from gymj.v4_agent import load_v4_actor_checkpoint, save_v4_actor_checkpoint

    cache_path = replay_dir / "train_cache_pon_v1.pt"
    if cache_path.exists():
        print(f"Loading cached Pon features from {cache_path} ...", flush=True)
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        data = _extract_cached_dataset(replay_dir, base_model, device)
        torch.save(data, cache_path)
        print(f"Saved Pon feature cache to {cache_path}", flush=True)

    base_actor, _ = load_v4_actor_checkpoint(base_model, device=device)

    configs = [
        {"lr": 3e-3, "wd": 1e-2, "l2_delta": 0.002, "cap_gain": 20.0, "epochs": 80},
        {"lr": 3e-3, "wd": 1e-2, "l2_delta": 0.01, "cap_gain": 20.0, "epochs": 80},
        {"lr": 2e-3, "wd": 1e-2, "l2_delta": 0.03, "cap_gain": 20.0, "epochs": 80},
        {"lr": 2e-3, "wd": 2e-2, "l2_delta": 0.08, "cap_gain": 15.0, "epochs": 80},
        {"lr": 1e-3, "wd": 2e-2, "l2_delta": 0.02, "cap_gain": 15.0, "epochs": 90},
        {"lr": 5e-3, "wd": 1e-2, "l2_delta": 0.005, "cap_gain": 25.0, "epochs": 80},
    ]

    best_cfg, best_adapter, best_val, best_ep = None, None, None, 0
    print("\n=== Hyperparameter search on Val split (strictly grouped by episode_seed) ===", flush=True)
    for i, cfg in enumerate(configs):
        adapter, ep, val_res = _train_one(
            data,
            base_actor,
            hidden_dim=args.hidden_dim,
            lr=cfg["lr"],
            wd=cfg["wd"],
            l2_delta=cfg["l2_delta"],
            cap_gain=cfg["cap_gain"],
            epochs=cfg["epochs"],
            batch_size=128,
            device=device,
            seed=20261207 + i * 19,
        )
        print(
            f"  cfg#{i} (lr={cfg['lr']}, l2={cfg['l2_delta']}, cap={cfg['cap_gain']}) "
            f"ep={ep:2d} | Val est_seat={val_res['est_seat_round_gain']:+.4f} "
            f"(flip={val_res['flip_pct']:.1f}%, |d|={val_res['delta_abs_mean']:.2f}/{val_res['delta_abs_max']:.2f})",
            flush=True,
        )
        if best_val is None or val_res["est_seat_round_gain"] > best_val["est_seat_round_gain"]:
            best_cfg, best_adapter, best_val, best_ep = cfg, adapter, val_res, ep

    train_res = _eval_split(best_adapter, data, "train", device)
    test_res = _eval_split(best_adapter, data, "test", device)

    print(f"\n=== Best config (ep={best_ep}): {best_cfg} ===", flush=True)
    for res in (train_res, best_val, test_res):
        print(
            f"\n[{res['split'].upper()}] n={res['n']} | flip={res['flip_pct']:.1f}% | "
            f"est_seat_round_gain={res['est_seat_round_gain']:+.4f} (oracle={res['oracle_seat_round_gain']:+.4f}) | "
            f"|d|={res['delta_abs_mean']:.2f}/{res['delta_abs_max']:.2f}",
            flush=True,
        )
        for sname, st in res["slices"].items():
            print(
                f"  {sname:36s} (n={st['n']:4d}): flip={st['flip_pct']:5.1f}% | "
                f"ev_gain={st['ev_gain']:+.3f} | popEV/sr={st['pop_ev_seat']:+.4f}",
                flush=True,
            )

    upgraded = upgrade_v4_actor_with_pon_adapter(base_actor, hidden_dim=args.hidden_dim)
    upgraded.pon_adapter.load_state_dict(best_adapter.state_dict(), strict=True)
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
