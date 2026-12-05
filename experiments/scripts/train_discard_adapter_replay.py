"""Train ONLY V4Actor.discard_adapter on 6,058 shuffled-suffix discard wait/draw roots + sh<=1 anchors.

Freezes the entire backbone, family_scorers, and kan_adapter (0.0% drift on pon/kan/hu/ready and sh>=2 discards).
Compares ctx_dim=0 (pure 28-dim explicit, 3,969 params) vs ctx_dim=16 (narrow context, 10,209 params)
strictly on Validation EV subject to Anchor Agreement >= 96.5%, then evaluates once on sealed Test.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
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
    h = int.from_bytes(hashlib.sha256(f"disc-split-v1:{seed}".encode()).digest()[:4], "little") % 1000
    if h < 750:
        return "train"
    if h < 875:
        return "val"
    return "test"


def _extract_cached_dataset(
    replay_dir: Path,
    episodes_path: Path,
    model_path: Path,
    runtime_dir: Path,
    max_anchors: int,
    device: str,
):
    # Ensure repo python dir is first for updated v4_actor.py, while _gymj comes from repo python or runtime
    # Ensure repository python/ is first on sys.path for updated v4_actor.py.
    # Load fast _gymj from runtime_dir? No, import gymj from repo python so we get our updated v4_actor.py,
    # and we only replay ~4,500 episodes once in C++ (~12s even on repo _gymj or fast if we load fast _gymj!).
    repo_py = Path(__file__).resolve().parents[2] / "python"
    if str(repo_py) not in sys.path:
        sys.path.insert(0, str(repo_py))

    # Optionally bind fast Release _gymj.pyd directly into sys.modules["gymj._gymj"] BEFORE importing gymj!
    pyd_candidates = list((Path(runtime_dir) / "gymj").glob("*.pyd"))
    if pyd_candidates:
        import importlib.util
        spec = importlib.util.spec_from_file_location("gymj._gymj", str(pyd_candidates[0]))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["gymj._gymj"] = mod
        spec.loader.exec_module(mod)

    from gymj._gymj import ActionEncoder, Arena, DecisionFeatureEncoder, ObservationEncoder
    from gymj.v4_actor import compute_discard_relative_features
    from gymj.v4_agent import load_v4_actor_checkpoint
    from gymj.v4_features import tensorize_v4_decisions

    episodes_by_seed = {}
    with episodes_path.open("r", encoding="utf-8") as f:
        for line in f:
            ep = json.loads(line)
            episodes_by_seed[ep["seed"]] = ep

    roots_dir = replay_dir / "roots"
    cases = [json.loads(line) for line in (replay_dir / "cases.jsonl").open("r", encoding="utf-8")]
    records = []
    replay_keys = set()
    for c in cases:
        rf = roots_dir / f"{c['episode_seed']}_{c['decision_index']}_{c['alt_action_id']}.json"
        if rf.exists():
            r = json.loads(rf.read_text(encoding="utf-8"))
            records.append(r)
            replay_keys.add((c["episode_seed"], c["decision_index"]))

    print(f"Loaded {len(records)} completed discard replay roots from {replay_dir}", flush=True)

    # Group replay roots by seed
    by_seed = {}
    for idx, r in enumerate(records):
        by_seed.setdefault(r["case"]["episode_seed"], []).append((idx, r))

    # Reconstruct replay root DecisionFeatures + sample regular sh<=1 discard anchors in one pass!
    t0 = time.perf_counter()
    rng = random.Random(20261205)
    replay_feats = [None] * len(records)
    anchor_feats = []
    anchor_seeds = []
    anchor_orig_ids = []

    all_seeds = sorted(episodes_by_seed.keys())
    # Sample at most 2 anchor sh<=1 discards per episode until max_anchors
    anchor_target_seeds = set(rng.sample(all_seeds, min(len(all_seeds), max_anchors)))
    need_seeds = set(by_seed.keys()) | anchor_target_seeds

    for seed in sorted(need_seeds):
        ep = episodes_by_seed[seed]
        root_items = by_seed.get(seed, [])
        root_by_step = {}
        for idx, r in root_items:
            root_by_step.setdefault(r["case"]["decision_index"], []).append((idx, r))

        want_anchor = (seed in anchor_target_seeds) and (len(anchor_feats) < max_anchors)
        max_step_needed = max(root_by_step.keys()) if root_by_step else -1

        ar = Arena(seed=ep["seed"], dealer=ep["dealer"])
        ar.start_round()
        ep_anchors = 0
        for step, (p, aid) in enumerate(ep["actions"]):
            if not want_anchor and step > max_step_needed:
                break
            dec = ar.current_decision()
            enc = ActionEncoder.encode_legal_actions(dec.legal_actions)
            if step in root_by_step:
                feat = DecisionFeatureEncoder.encode(ar, p)
                for idx, _ in root_by_step[step]:
                    replay_feats[idx] = feat
            elif want_anchor and ep_anchors < 2 and 0 <= aid < 27 and (seed, step) not in replay_keys:
                ids = enc.legal_action_ids
                if 83 not in ids and 84 not in ids:
                    legal_d = [x for x in ids if 0 <= x < 27]
                    if len(legal_d) >= 2:
                        obs = ObservationEncoder.encode(ar, p)
                        if int(obs.shanten) <= 1 and rng.random() < 0.25:
                            anchor_feats.append(DecisionFeatureEncoder.encode(ar, p))
                            anchor_seeds.append(seed)
                            anchor_orig_ids.append(int(aid))
                            ep_anchors += 1
                            if len(anchor_feats) >= max_anchors:
                                want_anchor = False
            ar.submit_action(enc.action_at(aid))

    assert all(x is not None for x in replay_feats)
    print(
        f"Reconstructed {len(replay_feats)} replay roots + {len(anchor_feats)} sh<=1 anchors "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    actor, _ = load_v4_actor_checkpoint(model_path, device=device)
    actor.eval()

    def _extract_batch_tensors(feats_seq):
        explicit_l, active_l, base_logits_l, state_l, act_l = [], [], [], [], []
        bs = 128
        with torch.inference_mode():
            for i in range(0, len(feats_seq), bs):
                batch = tensorize_v4_decisions(feats_seq[i:i + bs], device=device)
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
                explicit, active = compute_discard_relative_features(batch, logits, base_valid)
                explicit_l.append(explicit.cpu())
                active_l.append(active.cpu())
                base_logits_l.append(logits[:, :27].cpu())
                state_l.append(action_state.cpu())
                act_l.append(actions[:, :27].cpu())
        return (
            torch.cat(explicit_l, dim=0),
            torch.cat(active_l, dim=0),
            torch.cat(base_logits_l, dim=0),
            torch.cat(state_l, dim=0),
            torch.cat(act_l, dim=0),
        )

    t1 = time.perf_counter()
    r_exp, r_act, r_blog, r_st, r_ac = _extract_batch_tensors(replay_feats)
    a_exp, a_act, a_blog, a_st, a_ac = _extract_batch_tensors(anchor_feats)
    print(f"Extracted frozen GPU tensors in {time.perf_counter()-t1:.1f}s", flush=True)

    # Filter out any anchor row where discard_adapter isn't active OR where it's an un-replayed suboptimal root
    # (i.e., keep ONLY clean anchors: tenpai with live_gap==0, or shanten1 with eff_gap > -3/12,
    #  so anchors never contradict the replay targets!).
    row_a = torch.arange(len(anchor_orig_ids))
    orig_a_t = torch.tensor(anchor_orig_ids, dtype=torch.long)
    a_orig_active = a_act[row_a, orig_a_t]
    a_is_tenpai = a_exp[row_a, orig_a_t, 0] > 0.5
    a_live_gap = a_exp[row_a, orig_a_t, 4]   # (live - max_live) / 8.0
    a_eff_gap = a_exp[row_a, orig_a_t, 10]   # (eff - max_eff) / 12.0
    a_clean = a_orig_active & (
        (a_is_tenpai & (a_live_gap >= -1e-4))
        | ((~a_is_tenpai) & (a_eff_gap > -2.5 / 12.0))
    )
    a_keep = torch.where(a_clean)[0]
    a_exp = a_exp[a_keep]
    a_act = a_act[a_keep]
    a_blog = a_blog[a_keep]
    a_st = a_st[a_keep]
    a_ac = a_ac[a_keep]
    anchor_seeds = [anchor_seeds[int(i)] for i in a_keep]
    anchor_orig_ids = [anchor_orig_ids[int(i)] for i in a_keep]

    # Verify every replay root has BOTH orig and alt active!
    orig_ids = torch.tensor([r["case"]["orig_action_id"] for r in records], dtype=torch.long)
    alt_ids = torch.tensor([r["case"]["alt_action_id"] for r in records], dtype=torch.long)
    row_arange = torch.arange(len(records))
    both_active = r_act[row_arange, orig_ids] & r_act[row_arange, alt_ids]
    assert both_active.all(), f"some replay roots not active: {(~both_active).sum().item()}"

    # Verify base_logits argmax matches orig_action_id on replay roots
    base_argmax = r_blog.argmax(dim=1)
    match_rate = float((base_argmax == orig_ids).float().mean().item())
    print(f"Replay base argmax == orig_action_id: {100*match_rate:.2f}% | active anchors: {len(anchor_seeds)}", flush=True)

    gains = np.array([float(np.mean(r["alt_minus_orig"])) for r in records], dtype=np.float32)
    groups = np.array([0 if r["case"]["group"] == "tenpai" else 1 for r in records], dtype=np.int64)
    lose_fan = np.array(
        [1 if (r["case"]["group"] == "tenpai" and r["case"]["alt_max_fan"] < r["case"]["orig_max_fan"]) else 0 for r in records],
        dtype=np.int64,
    )
    subtypes = np.array([r["case"]["subtype"] for r in records])
    gaps = np.array([int(r["case"]["copy_gap"]) for r in records], dtype=np.int64)

    r_splits = np.array([_split_bucket(r["case"]["episode_seed"]) for r in records])
    a_splits = np.array([_split_bucket(s) for s in anchor_seeds])

    return {
        "actor": actor,
        "sample_feats": replay_feats[:32],
        "r_exp": r_exp, "r_act": r_act, "r_blog": r_blog, "r_st": r_st, "r_ac": r_ac,
        "r_orig": orig_ids, "r_alt": alt_ids, "r_gain": torch.from_numpy(gains),
        "r_group": groups, "r_lose_fan": lose_fan, "r_subtype": subtypes, "r_gap": gaps,
        "r_splits": r_splits,
        "a_exp": a_exp, "a_act": a_act, "a_blog": a_blog, "a_st": a_st, "a_ac": a_ac,
        "a_orig": torch.tensor(anchor_orig_ids, dtype=torch.long),
        "a_splits": a_splits,
    }


def _eval_split(adapter, data, split_name: str, device: str):
    adapter.eval()
    r_idx = np.where(data["r_splits"] == split_name)[0]
    a_idx = np.where(data["a_splits"] == split_name)[0]

    with torch.inference_mode():
        # Replay roots
        re = data["r_exp"][r_idx].to(device)
        ra = data["r_act"][r_idx].to(device)
        rb = data["r_blog"][r_idx].to(device)
        rs = data["r_st"][r_idx].to(device) if adapter.context_dim > 0 else None
        rac = data["r_ac"][r_idx].to(device) if adapter.context_dim > 0 else None
        r_delta = adapter.forward_from_features(re, rs, rac)
        r_delta = torch.where(ra, r_delta, torch.zeros_like(r_delta))
        r_final = rb + r_delta
        r_pred = r_final.argmax(dim=1).cpu().numpy()

        orig = data["r_orig"][r_idx].numpy()
        alt = data["r_alt"][r_idx].numpy()
        gains = data["r_gain"][r_idx].numpy()
        groups = data["r_group"][r_idx]
        lose_fan = data["r_lose_fan"][r_idx]
        subtypes = data["r_subtype"][r_idx]
        gaps = data["r_gap"][r_idx]

        # Binary (alt > orig) vs Full-27 argmax
        row_i = torch.arange(len(r_idx), device=device)
        alt_t = data["r_alt"][r_idx].to(device)
        orig_t = data["r_orig"][r_idx].to(device)
        pair_choose_alt = (r_final[row_i, alt_t] > r_final[row_i, orig_t]).cpu().numpy()

        picked_alt = (r_pred == alt)
        picked_orig = (r_pred == orig)
        picked_other = ~(picked_alt | picked_orig)

        # Conservative full-argmax EV: alt gets gain, orig gets 0, unmeasured 3rd gets 0
        full_ev = float(np.mean(gains * picked_alt.astype(np.float32)))
        pair_ev = float(np.mean(gains * pair_choose_alt.astype(np.float32)))
        always_alt_ev = float(np.mean(gains))
        oracle_ev = float(np.mean(np.maximum(gains, 0.0)))

        # Anchors
        ae = data["a_exp"][a_idx].to(device)
        aa = data["a_act"][a_idx].to(device)
        ab = data["a_blog"][a_idx].to(device)
        ast = data["a_st"][a_idx].to(device) if adapter.context_dim > 0 else None
        aac = data["a_ac"][a_idx].to(device) if adapter.context_dim > 0 else None
        a_delta = adapter.forward_from_features(ae, ast, aac)
        a_delta = torch.where(aa, a_delta, torch.zeros_like(a_delta))
        a_final = ab + a_delta
        a_base_pred = ab.argmax(dim=1)
        a_new_pred = a_final.argmax(dim=1)
        anchor_agree = float((a_new_pred == a_base_pred).float().mean().item())
        # Anchor KL
        p0 = torch.softmax(ab, dim=-1)
        log_p1 = torch.log_softmax(a_final, dim=-1)
        valid_a = torch.isfinite(ab)
        anchor_kl = float(
            torch.where(valid_a, p0 * (torch.log_softmax(ab, dim=-1) - log_p1), torch.zeros_like(p0))
            .sum(dim=-1)
            .mean()
            .item()
        )

    slices = {}
    slice_defs = {
        "tenpai_same_fan": (groups == 0) & (lose_fan == 0),
        "tenpai_lose_fan": (groups == 0) & (lose_fan == 1),
        "tenpai_trap": (subtypes == "tenpai_trap_wider_shape") & (lose_fan == 0),
        "tenpai_dead": (subtypes == "tenpai_dead_to_live"),
        "sh1_gap_3_5": (groups == 1) & (gaps <= 5),
        "sh1_gap>=6": (groups == 1) & (gaps >= 6),
    }
    for sname, sm in slice_defs.items():
        n = int(sm.sum())
        if n == 0:
            continue
        slices[sname] = {
            "n": n,
            "alt_rate": float(picked_alt[sm].mean()),
            "other_rate": float(picked_other[sm].mean()),
            "ev": float(np.mean(gains[sm] * picked_alt[sm].astype(np.float32))),
            "always_alt_ev": float(np.mean(gains[sm])),
        }

    return {
        "n_roots": len(r_idx),
        "n_anchors": len(a_idx),
        "full_ev": full_ev,
        "pair_ev": pair_ev,
        "always_alt_ev": always_alt_ev,
        "oracle_ev": oracle_ev,
        "alt_rate": float(picked_alt.mean()),
        "orig_rate": float(picked_orig.mean()),
        "other_rate": float(picked_other.mean()),
        "anchor_agree": anchor_agree,
        "anchor_kl": anchor_kl,
        "mean_abs_delta": float(r_delta[ra].abs().mean().item()),
        "slices": slices,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay-dir", type=Path, required=True)
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--runtime", type=Path, default=Path(__file__).resolve().parents[2] / "python")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-anchors", type=int, default=8000)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--gain-cap", type=float, default=20.0)
    p.add_argument("--min-anchor-agree", type=float, default=0.975)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20261205)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    data = _extract_cached_dataset(
        args.replay_dir, args.episodes, args.model, args.runtime, args.max_anchors, args.device
    )
    base_actor = data["actor"]

    from gymj.v4_actor import upgrade_v4_actor_with_discard_adapter
    from gymj.v4_agent import load_v4_actor_checkpoint, save_v4_actor_checkpoint
    from gymj.v4_features import tensorize_v4_decisions

    r_tr = np.where(data["r_splits"] == "train")[0]
    a_tr = np.where(data["a_splits"] == "train")[0]
    print(
        f"Splits -> Replay: train={len(r_tr)}, val={int((data['r_splits']=='val').sum())}, test={int((data['r_splits']=='test').sum())} | "
        f"Anchors: train={len(a_tr)}, val={int((data['a_splits']=='val').sum())}, test={int((data['a_splits']=='test').sum())}",
        flush=True,
    )

    # Preload training tensors on GPU
    r_exp_tr = data["r_exp"][r_tr].to(args.device)
    r_act_tr = data["r_act"][r_tr].to(args.device)
    r_blog_tr = data["r_blog"][r_tr].to(args.device)
    r_st_tr = data["r_st"][r_tr].to(args.device)
    r_ac_tr = data["r_ac"][r_tr].to(args.device)
    r_orig_tr = data["r_orig"][r_tr].to(args.device)
    r_alt_tr = data["r_alt"][r_tr].to(args.device)
    r_gain_tr = data["r_gain"][r_tr].to(args.device)
    r_y_tr = (r_gain_tr > 0.0).float()
    r_w_tr = r_gain_tr.abs().clamp(max=args.gain_cap)

    a_exp_tr = data["a_exp"][a_tr].to(args.device)
    a_act_tr = data["a_act"][a_tr].to(args.device)
    a_blog_tr = data["a_blog"][a_tr].to(args.device)
    a_st_tr = data["a_st"][a_tr].to(args.device)
    a_ac_tr = data["a_ac"][a_tr].to(args.device)
    a_p0_tr = torch.softmax(a_blog_tr, dim=-1)
    a_logp0_tr = torch.log_softmax(a_blog_tr, dim=-1)
    a_valid_tr = torch.isfinite(a_blog_tr)

    # Compare pure explicit (ctx=0) vs narrow context (ctx=16) across anchor weights
    configs = [
        {"name": "explicit_h64_kl1.0_d0.02",  "ctx": 0,  "hidden": 64, "lr": 1e-3, "kl_w": 1.0,  "d_l2": 0.02, "wd": 1e-3, "drop": 0.10},
        {"name": "explicit_h64_kl2.0_d0.02",  "ctx": 0,  "hidden": 64, "lr": 1e-3, "kl_w": 2.0,  "d_l2": 0.02, "wd": 1e-3, "drop": 0.10},
        {"name": "explicit_h64_kl4.0_d0.05",  "ctx": 0,  "hidden": 64, "lr": 1e-3, "kl_w": 4.0,  "d_l2": 0.05, "wd": 1e-3, "drop": 0.10},
        {"name": "explicit_h64_kl0.5_d0.01",  "ctx": 0,  "hidden": 64, "lr": 1e-3, "kl_w": 0.5,  "d_l2": 0.01, "wd": 1e-3, "drop": 0.10},
        {"name": "ctx16_h64_kl1.0_d0.02",     "ctx": 16, "hidden": 64, "lr": 5e-4, "kl_w": 1.0,  "d_l2": 0.02, "wd": 5e-3, "drop": 0.25},
        {"name": "ctx16_h64_kl2.0_d0.05",     "ctx": 16, "hidden": 64, "lr": 5e-4, "kl_w": 2.0,  "d_l2": 0.05, "wd": 5e-3, "drop": 0.25},
        {"name": "ctx16_h64_kl4.0_d0.05",     "ctx": 16, "hidden": 64, "lr": 5e-4, "kl_w": 4.0,  "d_l2": 0.05, "wd": 1e-2, "drop": 0.25},
    ]

    best_by_ctx = {}
    sweep = []

    for cfg in configs:
        torch.manual_seed(args.seed)
        up = upgrade_v4_actor_with_discard_adapter(
            base_actor,
            hidden_dim=cfg["hidden"],
            context_dim=cfg["ctx"],
        )
        adapter = up.discard_adapter
        for m in adapter.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = cfg["drop"]

        opt = torch.optim.AdamW(adapter.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        best_val_ev = -1e9
        best_state = None
        best_ep = 0

        n_r = len(r_tr)
        n_a = len(a_tr)
        for ep in range(1, args.epochs + 1):
            adapter.train()
            r_perm = torch.randperm(n_r, device=args.device)
            a_perm = torch.randperm(n_a, device=args.device)
            a_cursor = 0
            for s in range(0, n_r, args.batch_size):
                bi = r_perm[s:s + args.batch_size]
                bsz = bi.shape[0]
                if a_cursor + bsz > n_a:
                    a_perm = torch.randperm(n_a, device=args.device)
                    a_cursor = 0
                ai = a_perm[a_cursor:a_cursor + bsz]
                a_cursor += bsz

                # Replay batch: full-27 cross-entropy (target=alt if gain>0 else orig) weighted by |gain|
                # suppresses unmeasured 3rd discards while preserving exact E[gain|x]=0 decision boundary!
                rs = r_st_tr[bi] if cfg["ctx"] > 0 else None
                rac = r_ac_tr[bi] if cfg["ctx"] > 0 else None
                r_delta = adapter.forward_from_features(r_exp_tr[bi], rs, rac)
                r_mask = r_act_tr[bi]
                r_delta_m = torch.where(r_mask, r_delta, torch.zeros_like(r_delta))
                r_final = r_blog_tr[bi] + r_delta_m
                target_cls = torch.where(r_y_tr[bi] > 0.5, r_alt_tr[bi], r_orig_tr[bi])
                ce = F.cross_entropy(r_final, target_cls, reduction="none")
                loss_main = (ce * r_w_tr[bi]).sum() / r_w_tr[bi].sum().clamp_min(1.0)
                loss_r_l2 = (r_delta_m.pow(2).sum() / r_mask.sum().clamp_min(1).float())

                # Anchor batch
                ast = a_st_tr[ai] if cfg["ctx"] > 0 else None
                aac = a_ac_tr[ai] if cfg["ctx"] > 0 else None
                a_delta = adapter.forward_from_features(a_exp_tr[ai], ast, aac)
                a_mask = a_act_tr[ai]
                a_delta_m = torch.where(a_mask, a_delta, torch.zeros_like(a_delta))
                a_final = a_blog_tr[ai] + a_delta_m
                a_logp1 = torch.log_softmax(a_final, dim=-1)
                loss_kl = torch.where(
                    a_valid_tr[ai],
                    a_p0_tr[ai] * (a_logp0_tr[ai] - a_logp1),
                    torch.zeros_like(a_p0_tr[ai]),
                ).sum(dim=-1).mean()
                loss_a_l2 = (a_delta_m.pow(2).sum() / a_mask.sum().clamp_min(1).float())

                loss = loss_main + cfg["kl_w"] * loss_kl + cfg["d_l2"] * (loss_r_l2 + loss_a_l2)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
                opt.step()

            val_res = _eval_split(adapter, data, "val", args.device)
            if val_res["anchor_agree"] >= args.min_anchor_agree and val_res["full_ev"] > best_val_ev:
                best_val_ev = val_res["full_ev"]
                best_ep = ep
                best_state = copy.deepcopy(adapter.state_dict())

        if best_state is None:
            print(f"  [{cfg['name']:26s}] NO epoch passed anchor_agree >= {args.min_anchor_agree}", flush=True)
            continue

        adapter.load_state_dict(best_state)
        tr_res = _eval_split(adapter, data, "train", args.device)
        va_res = _eval_split(adapter, data, "val", args.device)
        print(
            f"  [{cfg['name']:26s}] ep={best_ep:2d} | "
            f"tr_ev={tr_res['full_ev']:+.3f} | val_ev={va_res['full_ev']:+.3f} (alt={100*va_res['alt_rate']:4.1f}% oth={100*va_res['other_rate']:3.1f}%) | "
            f"anc={100*va_res['anchor_agree']:5.2f}% kl={va_res['anchor_kl']:.4f} | "
            f"val_sf={va_res['slices']['tenpai_same_fan']['ev']:+.2f} lf={va_res['slices']['tenpai_lose_fan']['ev']:+.2f} "
            f"sh6={va_res['slices']['sh1_gap>=6']['ev']:+.2f}",
            flush=True,
        )
        entry = {
            "config": cfg,
            "best_epoch": best_ep,
            "state_dict": best_state,
            "train": tr_res,
            "val": va_res,
        }
        sweep.append({k: v for k, v in entry.items() if k != "state_dict"})
        ctx_key = cfg["ctx"]
        if ctx_key not in best_by_ctx or va_res["full_ev"] > best_by_ctx[ctx_key]["val"]["full_ev"]:
            best_by_ctx[ctx_key] = entry

    # Evaluate the best explicit (ctx=0) and best narrow-context (ctx=16) on SEALED TEST!
    print("\n=== VALIDATION WINNERS -> SEALED TEST COMPARISON ===", flush=True)
    test_summary = {}
    overall_best = None
    for ctx_key in sorted(best_by_ctx.keys()):
        win = best_by_ctx[ctx_key]
        cfg = win["config"]
        up = upgrade_v4_actor_with_discard_adapter(
            base_actor,
            hidden_dim=cfg["hidden"],
            context_dim=cfg["ctx"],
        )
        up.discard_adapter.load_state_dict(win["state_dict"])
        for m in up.discard_adapter.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = up.config.dropout
        up.eval()

        te_res = _eval_split(up.discard_adapter, data, "test", args.device)
        test_summary[f"ctx{ctx_key}"] = {
            "config": cfg,
            "best_epoch": win["best_epoch"],
            "train": win["train"],
            "val": win["val"],
            "test": te_res,
        }
        print(
            f"\n[ctx={ctx_key:2d}] {cfg['name']} @ ep {win['best_epoch']} "
            f"(params={sum(p.numel() for p in up.discard_adapter_parameters())}):",
            flush=True,
        )
        print(
            f"  Test (n={te_res['n_roots']}): full_ev={te_res['full_ev']:+.3f} (always_alt={te_res['always_alt_ev']:+.3f}, "
            f"oracle={te_res['oracle_ev']:+.3f}) | alt={100*te_res['alt_rate']:.1f}% orig={100*te_res['orig_rate']:.1f}% "
            f"other={100*te_res['other_rate']:.1f}% | anchor_agree={100*te_res['anchor_agree']:.2f}% (kl={te_res['anchor_kl']:.4f})",
            flush=True,
        )
        for sname, st in te_res["slices"].items():
            print(
                f"    {sname:18s} (n={st['n']:3d}): alt={100*st['alt_rate']:5.1f}% oth={100*st['other_rate']:4.1f}% | "
                f"ev={st['ev']:+.3f} (always_alt={st['always_alt_ev']:+.3f})",
                flush=True,
            )

        # Save each ctx winner separately so we can inspect or test either!
        sub_ckpt = args.out / f"actor_ctx{ctx_key}.pt"
        save_v4_actor_checkpoint(
            sub_ckpt,
            up,
            metadata={
                "base_model": str(args.model),
                "base_sha256": _sha256_file(args.model),
                "replay_dir": str(args.replay_dir),
                "selected_config": cfg,
                "selected_epoch": win["best_epoch"],
                "val_metrics": win["val"],
                "test_metrics": te_res,
            },
        )
        if overall_best is None or win["val"]["full_ev"] > overall_best[0]["val"]["full_ev"]:
            overall_best = (win, up, te_res)

    # Strict validation-selected overall winner -> actor.pt + bit-exact non-discard verification
    win, best_actor, best_te = overall_best
    sample_batch = tensorize_v4_decisions(data["sample_feats"], device=args.device)
    with torch.inference_mode():
        orig_logits = base_actor(sample_batch)
        new_logits = best_actor(sample_batch)
    non_disc_mask = sample_batch.action_legal & (sample_batch.action_type != 1)
    if non_disc_mask.any():
        non_disc_diff = float((new_logits[non_disc_mask] - orig_logits[non_disc_mask]).abs().max().item())
    else:
        non_disc_diff = 0.0
    print(f"\nOverall Validation Winner: {win['config']['name']} | max non-discard logit diff = {non_disc_diff:.2e}", flush=True)
    assert non_disc_diff == 0.0, f"non-discard logits drifted: {non_disc_diff}"

    out_ckpt = args.out / "actor.pt"
    save_v4_actor_checkpoint(
        out_ckpt,
        best_actor,
        metadata={
            "base_model": str(args.model),
            "base_sha256": _sha256_file(args.model),
            "replay_dir": str(args.replay_dir),
            "selected_config": win["config"],
            "selected_epoch": win["best_epoch"],
            "val_metrics": win["val"],
            "test_metrics": best_te,
        },
    )
    out_sha = _sha256_file(out_ckpt)
    (args.out / "summary.json").write_text(json.dumps({
        "checkpoint": str(out_ckpt),
        "sha256": out_sha,
        "selected_config": win["config"],
        "selected_epoch": win["best_epoch"],
        "winners_by_ctx": test_summary,
        "sweep": sweep,
    }, indent=2), encoding="utf-8")
    print(f"Saved overall winner to {out_ckpt} (SHA256: {out_sha[:12]}...)", flush=True)


if __name__ == "__main__":
    main()
