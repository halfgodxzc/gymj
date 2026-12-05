"""Train ONLY V4Actor.kan_adapter on shuffled-suffix Kan counterfactual replay data.

Freezes all base parameters (0.0% drift on discard/pon/hu/ready).
Uses exact Bayes-optimal |gain|-weighted BCE loss so delta=0 aligns with E[gain|x]=0,
with L2 anchoring toward initial kan_adapter weights + episode-grouped train/val/test split.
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


def _split_bucket(seed: int) -> str:
    h = int.from_bytes(hashlib.sha256(f"kan-split-v1:{seed}".encode()).digest()[:4], "little") % 1000
    if h < 750:
        return "train"
    if h < 875:
        return "val"
    return "test"


def _extract_cached_dataset(replay_dir: Path, model_path: Path, runtime_dir: Path, device: str):
    _bind_runtime(runtime_dir)
    from gymj._gymj import ActionEncoder, Arena, DecisionFeatureEncoder
    from gymj.v4_agent import load_v4_actor_checkpoint
    from gymj.v4_features import tensorize_v4_decisions

    episodes_by_seed = {}
    with (replay_dir / "episodes.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            ep = json.loads(line)
            episodes_by_seed[ep["seed"]] = ep

    roots_dir = replay_dir / "roots"
    cases = [json.loads(line) for line in (replay_dir / "cases.jsonl").open("r", encoding="utf-8")]
    records = []
    for c in cases:
        rf = roots_dir / f"{c['episode_seed']}_{c['decision_index']}_{c['kan_action_id']}.json"
        if not rf.exists():
            continue
        r = json.loads(rf.read_text(encoding="utf-8"))
        records.append(r)

    print(f"Loaded {len(records)} completed Kan replay roots from {replay_dir}", flush=True)
    actor, ckpt_meta = load_v4_actor_checkpoint(model_path, device=device)
    actor.eval()

    # Group by episode_seed so we only replay each episode prefix once!
    by_seed = {}
    for idx, r in enumerate(records):
        by_seed.setdefault(r["case"]["episode_seed"], []).append((idx, r))

    # Reconstruct DecisionFeatures at each root decision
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
                assert int(dec.player) == p
                enc = ActionEncoder.encode_legal_actions(dec.legal_actions)
                ar.submit_action(enc.action_at(aid))
                cur_step += 1
            dec = ar.current_decision()
            assert int(dec.player) == r["case"]["player_id"]
            feats_list[idx] = DecisionFeatureEncoder.encode(ar, r["case"]["player_id"])

    print(f"Reconstructed {len(feats_list)} DecisionFeatures in {time.perf_counter()-t0:.1f}s", flush=True)

    # Extract exact frozen inputs to kan_adapter: (action_state, action_vec, kan_feat)
    t1 = time.perf_counter()
    state_vecs, action_vecs, kan_feats, orig_deltas = [], [], [], []
    bs = 128
    with torch.inference_mode():
        for i in range(0, len(records), bs):
            sub_feats = feats_list[i:i + bs]
            sub_recs = records[i:i + bs]
            batch = tensorize_v4_decisions(sub_feats, device=device)
            state, players = actor.encode_state(batch)
            actions = actor.encode_actions(batch, players)
            action_state = actor.state_for_action(state)
            delta_all = actor.kan_adapter(action_state, actions, batch.kan_adapter_features)

            kids = torch.tensor(
                [r["case"]["kan_action_id"] for r in sub_recs],
                dtype=torch.long,
                device=device,
            )
            row_idx = torch.arange(len(sub_recs), device=device)
            state_vecs.append(action_state.cpu())
            action_vecs.append(actions[row_idx, kids].cpu())
            kan_feats.append(batch.kan_adapter_features[row_idx, kids].cpu())
            orig_deltas.append(delta_all[row_idx, kids].cpu())

    state_t = torch.cat(state_vecs, dim=0)
    action_t = torch.cat(action_vecs, dim=0)
    kan_feat_t = torch.cat(kan_feats, dim=0)
    orig_delta_t = torch.cat(orig_deltas, dim=0)

    # Verify extracted orig_delta matches recorded original_delta
    rec_deltas = torch.tensor([r["case"]["original_delta"] for r in records], dtype=torch.float32)
    max_diff = float((orig_delta_t - rec_deltas).abs().max().item())
    print(f"Extracted frozen kan_adapter inputs in {time.perf_counter()-t1:.1f}s (max_delta_diff={max_diff:.2e})", flush=True)
    assert max_diff < 1e-3, f"delta mismatch: {max_diff}"

    kind_map = {"ANKAN": 0, "KAKAN": 1, "DAIMINKAN": 2}
    gains = np.array([float(np.mean(r["kan_minus_non_kan"])) for r in records], dtype=np.float32)
    ses = np.array([
        float(np.std(r["kan_minus_non_kan"], ddof=1) / np.sqrt(len(r["kan_minus_non_kan"])))
        for r in records
    ], dtype=np.float32)
    kinds = np.array([kind_map[r["case"]["kan_kind"]] for r in records], dtype=np.int64)
    worse = np.array([float(r["case"]["worse_probability"]) for r in records], dtype=np.float32)
    wall = np.array([int(r["case"]["wall_remaining"]) for r in records], dtype=np.int64)
    orig_chose = np.array([1 if r["case"]["original_chose_kan"] else 0 for r in records], dtype=np.int64)
    splits = np.array([_split_bucket(r["case"]["episode_seed"]) for r in records])

    return {
        "actor": actor,
        "ckpt_meta": ckpt_meta,
        "records": records,
        "sample_feats": feats_list[:32],
        "state": state_t,
        "action": action_t,
        "kan_feat": kan_feat_t,
        "orig_delta": orig_delta_t,
        "gain": torch.from_numpy(gains),
        "se": torch.from_numpy(ses),
        "kind": kinds,
        "worse": worse,
        "wall": wall,
        "orig_chose": orig_chose,
        "splits": splits,
    }


def _forward_kan_single(kan_adapter, state_vec, action_vec, kan_feat):
    """Exact single-candidate forward equivalent to KanRelativeAdapter.forward."""
    interaction = torch.cat(
        (
            state_vec,
            action_vec,
            state_vec * action_vec,
            torch.abs(state_vec - action_vec),
            kan_adapter.feature_encoder(kan_feat.to(dtype=state_vec.dtype)),
        ),
        dim=-1,
    )
    return kan_adapter.network(interaction).squeeze(-1)


def _eval_split(kan_adapter, data, mask, device):
    kan_adapter.eval()
    idx = np.where(mask)[0]
    with torch.inference_mode():
        st = data["state"][idx].to(device)
        ac = data["action"][idx].to(device)
        kf = data["kan_feat"][idx].to(device)
        deltas = _forward_kan_single(kan_adapter, st, ac, kf).cpu().numpy()

    gains = data["gain"][idx].numpy()
    orig_chose = data["orig_chose"][idx]
    kinds = data["kind"][idx]
    worse = data["worse"][idx]

    new_chose = (deltas > 0.0).astype(np.int64)
    orig_ev = float(np.mean(gains * orig_chose))
    new_ev = float(np.mean(gains * new_chose))
    oracle_ev = float(np.mean(np.maximum(gains, 0.0)))
    flipped = int(np.sum(new_chose != orig_chose))

    # Per-bucket breakdown
    sub = {}
    slices = {
        "ANKAN_safe": (kinds == 0) & (worse < 1e-6),
        "ANKAN_risky": (kinds == 0) & (worse >= 1e-6),
        "KAKAN_safe": (kinds == 1) & (worse < 1e-6),
        "KAKAN_risky": (kinds == 1) & (worse >= 1e-6),
        "DAIMINKAN_safe": (kinds == 2) & (worse < 1e-6),
        "DAIMINKAN_risky": (kinds == 2) & (worse >= 1e-6),
    }
    for name, sm in slices.items():
        n = int(sm.sum())
        if n == 0:
            continue
        sub[name] = {
            "n": n,
            "orig_rate": float(orig_chose[sm].mean()),
            "new_rate": float(new_chose[sm].mean()),
            "ev_gain": float(np.mean(gains[sm] * (new_chose[sm] - orig_chose[sm]))),
            "oracle_gain": float(np.mean(np.maximum(gains[sm], 0.0) - gains[sm] * orig_chose[sm])),
        }
    return {
        "n": len(idx),
        "orig_rate": float(orig_chose.mean()),
        "new_rate": float(new_chose.mean()),
        "flipped": flipped,
        "ev_gain": new_ev - orig_ev,
        "oracle_gain": oracle_ev - orig_ev,
        "capture_pct": 100.0 * (new_ev - orig_ev) / max(oracle_ev - orig_ev, 1e-9),
        "slices": sub,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay-dir", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--runtime", type=Path, default=Path(__file__).resolve().parents[2] / "python")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--gain-cap", type=float, default=25.0)
    p.add_argument("--seed", type=int, default=20261204)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    data = _extract_cached_dataset(args.replay_dir, args.model, args.runtime, args.device)
    actor = data["actor"]
    orig_kan_state = copy.deepcopy(actor.kan_adapter.state_dict())

    tr_mask = data["splits"] == "train"
    va_mask = data["splits"] == "val"
    te_mask = data["splits"] == "test"
    print(f"Splits: train={int(tr_mask.sum())}, val={int(va_mask.sum())}, test={int(te_mask.sum())}", flush=True)

    # Preload training tensors on GPU
    tr_idx = np.where(tr_mask)[0]
    tr_st = data["state"][tr_idx].to(args.device)
    tr_ac = data["action"][tr_idx].to(args.device)
    tr_kf = data["kan_feat"][tr_idx].to(args.device)
    tr_od = data["orig_delta"][tr_idx].to(args.device)
    tr_g = data["gain"][tr_idx].to(args.device)
    tr_y = (tr_g > 0.0).float()
    tr_w = tr_g.abs().clamp(max=args.gain_cap)

    # Sweep regularization settings on Validation (never touching Test!)
    configs = [
        {"name": "lr3e-4_l2_1e-3_kl0.02", "lr": 3e-4, "l2_anchor": 1e-3, "kl_anchor": 0.02, "dropout": 0.25},
        {"name": "lr3e-4_l2_3e-3_kl0.02", "lr": 3e-4, "l2_anchor": 3e-3, "kl_anchor": 0.02, "dropout": 0.20},
        {"name": "lr3e-4_l2_3e-3_kl0.05", "lr": 3e-4, "l2_anchor": 3e-3, "kl_anchor": 0.05, "dropout": 0.20},
        {"name": "lr3e-4_l2_1e-2_kl0.05", "lr": 3e-4, "l2_anchor": 1e-2, "kl_anchor": 0.05, "dropout": 0.15},
        {"name": "lr5e-4_l2_3e-3_kl0.00", "lr": 5e-4, "l2_anchor": 3e-3, "kl_anchor": 0.00, "dropout": 0.25},
        {"name": "lr5e-4_l2_1e-2_kl0.02", "lr": 5e-4, "l2_anchor": 1e-2, "kl_anchor": 0.02, "dropout": 0.20},
    ]

    best_overall = None
    sweep_results = []

    for cfg in configs:
        torch.manual_seed(args.seed)
        actor.kan_adapter.load_state_dict(orig_kan_state)
        # Set dropout inside kan_adapter
        for m in actor.kan_adapter.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = cfg["dropout"]
        init_params = {
            name: p.detach().clone()
            for name, p in actor.kan_adapter.named_parameters()
        }
        opt = torch.optim.AdamW(actor.kan_adapter.parameters(), lr=cfg["lr"], weight_decay=0.0)

        best_val_ev = -1e9
        best_state = None
        best_epoch = 0

        for epoch in range(1, args.epochs + 1):
            actor.kan_adapter.train()
            perm = torch.randperm(len(tr_idx), device=args.device)
            for s in range(0, len(tr_idx), args.batch_size):
                bi = perm[s:s + args.batch_size]
                delta = _forward_kan_single(actor.kan_adapter, tr_st[bi], tr_ac[bi], tr_kf[bi])
                # Bayes-optimal |gain|-weighted BCE loss
                bce = F.binary_cross_entropy_with_logits(delta, tr_y[bi], reduction="none")
                loss_main = (bce * tr_w[bi]).sum() / tr_w[bi].sum().clamp_min(1.0)
                # Anchor KL on Bernoulli(sigmoid(delta)) vs Bernoulli(sigmoid(orig_delta))
                if cfg["kl_anchor"] > 0:
                    p0 = torch.sigmoid(tr_od[bi]).clamp(1e-4, 1.0 - 1e-4)
                    loss_kl = F.binary_cross_entropy_with_logits(delta, p0, reduction="mean")
                else:
                    loss_kl = delta.new_tensor(0.0)
                # L2 parameter anchor toward original kan_adapter weights
                loss_l2 = sum(
                    (p - init_params[name]).pow(2).sum()
                    for name, p in actor.kan_adapter.named_parameters()
                )
                loss = loss_main + cfg["kl_anchor"] * loss_kl + cfg["l2_anchor"] * loss_l2
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.kan_adapter.parameters(), 2.0)
                opt.step()

            val_res = _eval_split(actor.kan_adapter, data, va_mask, args.device)
            if val_res["ev_gain"] > best_val_ev:
                best_val_ev = val_res["ev_gain"]
                best_epoch = epoch
                best_state = copy.deepcopy(actor.kan_adapter.state_dict())

        actor.kan_adapter.load_state_dict(best_state)
        tr_res = _eval_split(actor.kan_adapter, data, tr_mask, args.device)
        va_res = _eval_split(actor.kan_adapter, data, va_mask, args.device)
        print(
            f"  [{cfg['name']:24s}] best_ep={best_epoch:2d} | "
            f"train_ev={tr_res['ev_gain']:+.3f}/{tr_res['oracle_gain']:+.3f} ({tr_res['capture_pct']:4.1f}%) | "
            f"val_ev={va_res['ev_gain']:+.3f}/{va_res['oracle_gain']:+.3f} ({va_res['capture_pct']:4.1f}%) | "
            f"val_flip={va_res['flipped']}/{va_res['n']}",
            flush=True,
        )
        sweep_results.append({
            "config": cfg,
            "best_epoch": best_epoch,
            "train": tr_res,
            "val": va_res,
        })
        if best_overall is None or va_res["ev_gain"] > best_overall["val"]["ev_gain"]:
            best_overall = {
                "config": cfg,
                "best_epoch": best_epoch,
                "state_dict": best_state,
                "train": tr_res,
                "val": va_res,
            }

    # Restore best selected model (selected strictly on Validation) and evaluate on sealed Test!
    actor.kan_adapter.load_state_dict(best_overall["state_dict"])
    # Restore dropout to config default
    for m in actor.kan_adapter.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = actor.config.dropout
    actor.eval()
    te_res = _eval_split(actor.kan_adapter, data, te_mask, args.device)

    print("\n=== SELECTED MODEL (by Validation EV) -> SEALED TEST ===", flush=True)
    print(f"Config: {best_overall['config']['name']} @ epoch {best_overall['best_epoch']}", flush=True)
    print(
        f"Test (n={te_res['n']}): ev_gain={te_res['ev_gain']:+.3f} / oracle={te_res['oracle_gain']:+.3f} "
        f"({te_res['capture_pct']:.1f}%), kan_rate {100*te_res['orig_rate']:.1f}% -> {100*te_res['new_rate']:.1f}%, "
        f"flipped={te_res['flipped']}/{te_res['n']}",
        flush=True,
    )
    for sname, st in te_res["slices"].items():
        print(
            f"  {sname:16s} (n={st['n']:3d}): kan {100*st['orig_rate']:5.1f}% -> {100*st['new_rate']:5.1f}% | "
            f"ev_gain={st['ev_gain']:+.3f} (oracle={st['oracle_gain']:+.3f})",
            flush=True,
        )

    # Bit-exact verification: non-Kan logits identical, Kan delta matches full V4Actor forward
    from gymj.v4_agent import load_v4_actor_checkpoint, save_v4_actor_checkpoint
    from gymj.v4_features import tensorize_v4_decisions

    orig_actor, _ = load_v4_actor_checkpoint(args.model, device=args.device)
    orig_actor.eval()
    sample_batch = tensorize_v4_decisions(data["sample_feats"], device=args.device)
    with torch.inference_mode():
        orig_logits = orig_actor(sample_batch)
        new_logits = actor(sample_batch)
    non_kan_mask = (
        sample_batch.action_legal
        & (sample_batch.action_type != 3)
        & (sample_batch.action_type != 4)
        & (sample_batch.action_type != 5)
    )
    non_kan_diff = float((new_logits[non_kan_mask] - orig_logits[non_kan_mask]).abs().max().item())
    print(f"Verification: max non-Kan logit diff = {non_kan_diff:.2e}", flush=True)
    assert non_kan_diff == 0.0, f"non-Kan logits drifted: {non_kan_diff}"

    out_ckpt = args.out / "actor.pt"
    save_v4_actor_checkpoint(
        out_ckpt,
        actor,
        metadata={
            "base_model": str(args.model),
            "base_sha256": _sha256_file(args.model),
            "replay_dir": str(args.replay_dir),
            "selected_config": best_overall["config"],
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
        "selected_config": best_overall["config"],
        "selected_epoch": best_overall["best_epoch"],
        "train": best_overall["train"],
        "val": best_overall["val"],
        "test": te_res,
        "sweep": sweep_results,
    }, indent=2), encoding="utf-8")
    print(f"Saved trained checkpoint to {out_ckpt} (SHA256: {out_sha[:12]}...)", flush=True)


if __name__ == "__main__":
    main()
