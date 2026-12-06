"""Train ONLY V4Actor.early_discard_adapter (sh in {2, 3}) on the 8,000 sh=2,3 counterfactual roots
plus clean HitMax sh=2,3 anchors from the same episodes.

Freezes the entire backbone, family_scorers, kan_adapter, discard_adapter (sh in {0,1}),
and chongfeng_adapter (0.00e+00 drift on sh=0,1, all 1s/8p chicken decisions, and Pon/Kan/Ready/Hu).
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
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
    h = int.from_bytes(hashlib.sha256(f"sh23-split-v1:{seed}".encode()).digest()[:4], "little") % 1000
    if h < 750:
        return "train"
    if h < 875:
        return "val"
    return "test"


def _hand_sh_eff(hand):
    routes = list(hand.routes)
    min_sh = min(int(r.shanten) for r in routes)
    rows = [r.effective_draws.remaining_by_tile for r in routes if int(r.shanten) == min_sh]
    eff = int(sum(max(vals) for vals in zip(*rows))) if rows else 0
    return min_sh, eff


def _extract_cached_dataset(replay_dir: Path, model_path: Path, device: str, max_anchors: int = 6000):
    repo_py = Path(__file__).resolve().parents[1] / "python"
    if str(repo_py) not in sys.path:
        sys.path.insert(0, str(repo_py))

    from gymj._gymj import ActionEncoder, Arena, DecisionFeatureEncoder
    from gymj.v4_actor import compute_early_discard_relative_features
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

    sel_per_st = {}
    for r in all_records:
        st = r["case"]["stratum"]
        sel_per_st[st] = sel_per_st.get(st, 0) + 1
    strata_weights = {
        st: float(pools[st]) / max(sel_per_st.get(st, 1), 1)
        for st in pools
    }
    print("Strata inverse-sampling weights:", {k: round(v, 3) for k, v in strata_weights.items()}, flush=True)

    # Filter out chicken-involved roots upfront (guarded out by architecture)
    records = [
        r for r in all_records
        if (not r["case"]["orig_is_chicken"]) and (not r["case"]["alt_is_chicken"])
    ]
    print(f"Non-chicken sh=2,3 roots: {len(records)} / {len(all_records)}", flush=True)

    by_seed = {}
    for idx, r in enumerate(records):
        by_seed.setdefault(r["case"]["episode_seed"], []).append((idx, r))

    # Reconstruct DecisionFeatures for all replayed roots + sample clean HitMax sh=2,3 anchors
    feats_list = [None] * len(records)
    anchor_feats = []
    anchor_seeds = []
    anchor_orig_ids = []
    rng = random.Random(20261206)
    all_ep_seeds = sorted(episodes_by_seed.keys())
    rng.shuffle(all_ep_seeds)
    anchor_ep_set = set(all_ep_seeds[:900])  # ~900 episodes yield ~6k clean HitMax sh=2,3 anchors

    t0 = time.perf_counter()
    for seed in sorted(episodes_by_seed.keys()):
        items = by_seed.get(seed, [])
        need_anchors = (seed in anchor_ep_set) and (len(anchor_feats) < max_anchors)
        if not items and not need_anchors:
            continue
        ep = episodes_by_seed[seed]
        target_map = {r["case"]["decision_index"]: (idx, r) for idx, r in items}
        max_step = len(ep["actions"]) if need_anchors else max(target_map.keys()) + 1

        ar = Arena(seed=ep["seed"], dealer=ep["dealer"])
        ar.start_round()
        for step in range(max_step):
            if ar.finished:
                break
            p, aid = ep["actions"][step]
            dec = ar.current_decision()
            enc = ActionEncoder.encode_legal_actions(dec.legal_actions)
            if step in target_map:
                idx, r = target_map[step]
                assert int(dec.player) == r["case"]["player_id"]
                feats_list[idx] = DecisionFeatureEncoder.encode(ar, r["case"]["player_id"])
            elif need_anchors and len(anchor_feats) < max_anchors and 0 <= aid < 27 and aid not in (16, 18):
                ids = list(enc.legal_action_ids)
                if 83 not in ids and 84 not in ids:
                    legal_d = [a for a in ids if 0 <= a < 27]
                    if len(legal_d) >= 2:
                        f = DecisionFeatureEncoder.encode(ar, int(dec.player))
                        sh_eff = {t: _hand_sh_eff(f.actions[t].post_hand) for t in legal_d}
                        msh = min(v[0] for v in sh_eff.values())
                        if msh in (2, 3) and sh_eff[aid][0] == msh:
                            max_e = max(v[1] for t, v in sh_eff.items() if v[0] == msh and t not in (16, 18))
                            if sh_eff[aid][1] >= max_e:
                                anchor_feats.append(f)
                                anchor_seeds.append(seed)
                                anchor_orig_ids.append(aid)
            ar.submit_action(enc.action_at(aid))

    print(
        f"Reconstructed {len(feats_list)} replay features + {len(anchor_feats)} clean HitMax anchors in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    actor, _ = load_v4_actor_checkpoint(model_path, device=device)
    actor.eval()

    def extract_frozen(flist):
        ex_l, ac_l, bl_l = [], [], []
        bs = 128
        with torch.inference_mode():
            for i in range(0, len(flist), bs):
                batch = tensorize_v4_decisions(flist[i : i + bs], device=device)
                logits = actor(batch)
                base_valid = batch.selectable_actions & (batch.action_family < len(actor.family_scorers))
                ef, ea = compute_early_discard_relative_features(batch, logits, base_valid)
                ex_l.append(ef.cpu())
                ac_l.append(ea.cpu())
                bl_l.append(logits[:, :27].cpu())
        return torch.cat(ex_l, dim=0), torch.cat(ac_l, dim=0), torch.cat(bl_l, dim=0)

    t1 = time.perf_counter()
    ed_exp, ed_act, base_logits = extract_frozen(feats_list)
    anc_exp, anc_act, anc_bl = extract_frozen(anchor_feats)

    orig_ids = torch.tensor([r["case"]["orig_action_id"] for r in records], dtype=torch.long)
    alt_ids = torch.tensor([r["case"]["alt_action_id"] for r in records], dtype=torch.long)
    row_i = torch.arange(len(records))
    both_active = ed_act[row_i, orig_ids] & ed_act[row_i, alt_ids]
    orig_is_argmax = base_logits.argmax(dim=1) == orig_ids
    print(
        f"Extracted frozen features in {time.perf_counter()-t1:.1f}s "
        f"(both_active={100.0*both_active.float().mean().item():.2f}%, "
        f"orig_is_argmax={100.0*orig_is_argmax.float().mean().item():.2f}%)",
        flush=True,
    )

    keep_idx = np.where(both_active.numpy())[0]
    if len(keep_idx) < len(records):
        records = [records[k] for k in keep_idx]
        ed_exp = ed_exp[keep_idx]
        ed_act = ed_act[keep_idx]
        base_logits = base_logits[keep_idx]
        orig_ids = orig_ids[keep_idx]
        alt_ids = alt_ids[keep_idx]

    anc_oid = torch.tensor(anchor_orig_ids, dtype=torch.long)
    anc_keep = anc_act[torch.arange(len(anc_oid)), anc_oid] & (anc_bl.argmax(dim=1) == anc_oid)
    anc_idx = np.where(anc_keep.numpy())[0]
    anc_exp = anc_exp[anc_idx]
    anc_act = anc_act[anc_idx]
    anc_bl = anc_bl[anc_idx]
    anc_oid = anc_oid[anc_idx]
    anc_splits = np.array([_split_bucket(anchor_seeds[k]) for k in anc_idx])
    print(f"Kept {len(anc_oid)} active clean HitMax anchors", flush=True)

    gains = np.array([float(np.mean([s[1] - s[0] for s in r["scores"]])) for r in records], dtype=np.float32)
    pop_w = np.array([strata_weights[r["case"]["stratum"]] for r in records], dtype=np.float32)
    strata = np.array([r["case"]["stratum"] for r in records])
    min_sh = np.array([int(r["case"]["min_sh"]) for r in records], dtype=np.int64)
    eff_gap = np.array([int(r["case"]["eff_gap"]) for r in records], dtype=np.int64)
    is_pure = np.array([1 if r["case"]["is_pure"] else 0 for r in records], dtype=np.int64)
    lose_big = np.array([1 if r["case"]["lose_big"] else 0 for r in records], dtype=np.int64)
    alt_copies = np.array([int(r["case"]["alt_copies"]) for r in records], dtype=np.int64)
    splits = np.array([_split_bucket(r["case"]["episode_seed"]) for r in records])

    return {
        "ed_exp": ed_exp,
        "ed_act": ed_act,
        "base_logits": base_logits,
        "orig_ids": orig_ids,
        "alt_ids": alt_ids,
        "gains": gains,
        "pop_w": pop_w,
        "strata": strata,
        "min_sh": min_sh,
        "eff_gap": eff_gap,
        "is_pure": is_pure,
        "lose_big": lose_big,
        "alt_copies": alt_copies,
        "splits": splits,
        "anc_exp": anc_exp,
        "anc_act": anc_act,
        "anc_bl": anc_bl,
        "anc_oid": anc_oid,
        "anc_splits": anc_splits,
        "total_games": int(meta["games"]),
    }


def _eval_split(adapter, data, split_name: str, device: str) -> dict:
    mask = data["splits"] == split_name
    idx = np.where(mask)[0]
    exp = data["ed_exp"][idx].to(device)
    act = data["ed_act"][idx].to(device)
    blog = data["base_logits"][idx].to(device)
    oid = data["orig_ids"][idx].to(device)
    aid = data["alt_ids"][idx].to(device)

    amask = data["anc_splits"] == split_name
    aidx = np.where(amask)[0]

    adapter.eval()
    with torch.inference_mode():
        delta = adapter.forward_from_features(exp)
        delta = torch.where(act, delta, torch.zeros_like(delta))
        new_l = blog + delta
        row_i = torch.arange(len(idx), device=device)
        pair_flip = (new_l[row_i, aid] > new_l[row_i, oid]).cpu().numpy()

        safe_nl = torch.where(torch.isfinite(new_l), new_l, torch.full_like(new_l, -1.0e9))
        full_pred = safe_nl.argmax(dim=1).cpu().numpy()
        oid_np = oid.cpu().numpy()
        aid_np = aid.cpu().numpy()
        pick_orig = full_pred == oid_np
        pick_alt = full_pred == aid_np
        pick_other = (~pick_orig) & (~pick_alt)
        d_mean = float(delta[act].abs().mean().item())
        d_max = float(delta[act].abs().max().item())

        # Anchor agreement (100% by architecture when HitMax anchors are inactive)
        if len(aidx) > 0:
            a_exp = data["anc_exp"][aidx].to(device)
            a_act = data["anc_act"][aidx].to(device)
            a_bl = data["anc_bl"][aidx].to(device)
            a_oid = data["anc_oid"][aidx].to(device)
            a_d = torch.where(a_act, adapter.forward_from_features(a_exp), torch.zeros_like(a_bl))
            a_nl = torch.where(torch.isfinite(a_bl + a_d), a_bl + a_d, torch.full_like(a_bl, -1.0e9))
            anc_agree = 100.0 * float((a_nl.argmax(dim=1) == a_oid).float().mean().item())
        else:
            anc_agree = 100.0

    gains = data["gains"][idx]
    pop_w = data["pop_w"][idx]
    min_sh = data["min_sh"][idx]
    eff_gap = data["eff_gap"][idx]
    is_pure = data["is_pure"][idx]
    lose_big = data["lose_big"][idx]
    alt_copies = data["alt_copies"][idx]

    split_frac = 0.75 if split_name == "train" else 0.125
    n_seats = data["total_games"] * 4.0 * split_frac
    ev_sum = float(np.sum(pop_w * np.where(pair_flip, gains, 0.0)))
    est_seat = ev_sum / n_seats
    pop_ev_opp = ev_sum / max(float(np.sum(pop_w)), 1.0)

    slices_def = {
        "sh2_pure_gap>=3_c1": (min_sh == 2) & (is_pure == 1) & (eff_gap >= 3) & (alt_copies == 1),
        "sh2_pure_gap1-2": (min_sh == 2) & (is_pure == 1) & (eff_gap <= 2),
        "sh2_lose_big": (min_sh == 2) & (lose_big == 1),
        "sh3_pure_gap>=2_c1": (min_sh == 3) & (is_pure == 1) & (eff_gap >= 2) & (alt_copies == 1),
        "sh3_lose_big": (min_sh == 3) & (lose_big == 1),
        "pure_break_pair_c>=2": (is_pure == 1) & (eff_gap >= 3) & (alt_copies >= 2),
    }
    sl_out = {}
    for sname, smask in slices_def.items():
        cnt = int(smask.sum())
        if cnt == 0:
            continue
        fl = pair_flip[smask]
        g = gains[smask]
        sl_out[sname] = {
            "n": cnt,
            "flip_pct": 100.0 * float(np.mean(fl)),
            "ev_gain": float(np.mean(np.where(fl, g, 0.0))),
        }

    return {
        "split": split_name,
        "n": len(idx),
        "pair_flip_pct": 100.0 * float(np.mean(pair_flip)),
        "full_orig_pct": 100.0 * float(np.mean(pick_orig)),
        "full_alt_pct": 100.0 * float(np.mean(pick_alt)),
        "full_other_pct": 100.0 * float(np.mean(pick_other)),
        "anchor_agree_pct": anc_agree,
        "pop_ev_per_opp": pop_ev_opp,
        "est_seat_round_gain": est_seat,
        "delta_abs_mean": d_mean,
        "delta_abs_max": d_max,
        "slices": sl_out,
    }


def _train_one(data, base_actor, *, hidden_dim: int, lr: float, wd: float, l2_delta: float, anchor_w: float, anc_hit_w: float, cap_gain: float, epochs: int, batch_size: int, device: str, seed: int):
    from gymj.v4_actor import EarlyDiscardRelativeAdapter

    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = replace(base_actor.config, early_discard_adapter_enabled=True, early_discard_adapter_hidden_dim=hidden_dim)
    adapter = EarlyDiscardRelativeAdapter(cfg).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=wd)

    tr_idx = np.where(data["splits"] == "train")[0]
    exp_tr = data["ed_exp"][tr_idx].to(device)
    act_tr = data["ed_act"][tr_idx].to(device)
    blog_tr = data["base_logits"][tr_idx].to(device)
    oid_tr = data["orig_ids"][tr_idx].to(device)
    aid_tr = data["alt_ids"][tr_idx].to(device)
    gains_tr = torch.from_numpy(data["gains"][tr_idx]).to(device)
    pop_w_tr = torch.from_numpy(data["pop_w"][tr_idx]).to(device)

    raw_w = pop_w_tr * gains_tr.abs().clamp(max=cap_gain)
    norm_w = raw_w / raw_w.mean().clamp_min(1e-6)
    target_y = (gains_tr > 0.0).float()
    neg_root = (gains_tr <= 0.0).float()

    atr_idx = np.where(data["anc_splits"] == "train")[0]
    aexp_tr = data["anc_exp"][atr_idx].to(device)
    aact_tr = data["anc_act"][atr_idx].to(device)
    abl_tr = data["anc_bl"][atr_idx].to(device)

    best_score = -1e9
    best_state = None
    best_ep = 0

    n_tr = len(tr_idx)
    n_atr = len(atr_idx)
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
            dm = torch.where(ac, delta, torch.zeros_like(delta))
            nl = bl + dm

            safe_bl = torch.where(ac, bl, torch.full_like(bl, -1.0e9))
            safe_nl = torch.where(ac, nl, torch.full_like(nl, -1.0e9))
            target_idx = torch.where(y > 0.5, ai, oi)
            ce = F.cross_entropy(safe_nl, target_idx, reduction="none")
            loss_ce = (w * ce).mean()

            # KL anchor on negative-gain roots
            p_orig = F.softmax(safe_bl, dim=-1)
            log_p_new = F.log_softmax(safe_nl, dim=-1)
            kl_neg = -(p_orig * (log_p_new - torch.log(p_orig.clamp_min(1e-9)))).sum(dim=-1)
            loss_neg_anc = (nr * kl_neg).mean()

            # Clean HitMax anchor KL (if any anchors are active)
            if n_atr > 0:
                ab = torch.randint(0, n_atr, (len(b),), device=device)
                a_ac = aact_tr[ab]
                a_bl = abl_tr[ab]
                a_dm = torch.where(a_ac, adapter.forward_from_features(aexp_tr[ab]), torch.zeros_like(a_bl))
                sa_bl = torch.where(a_ac, a_bl, torch.full_like(a_bl, -1.0e9))
                sa_nl = torch.where(a_ac, a_bl + a_dm, torch.full_like(a_bl, -1.0e9))
                pa_orig = F.softmax(sa_bl, dim=-1)
                log_pa_new = F.log_softmax(sa_nl, dim=-1)
                loss_hit_anc = -(pa_orig * (log_pa_new - torch.log(pa_orig.clamp_min(1e-9)))).sum(dim=-1).mean()
            else:
                loss_hit_anc = torch.zeros((), device=device)

            loss_l2 = (dm.pow(2) * ac.float()).sum() / ac.float().sum().clamp_min(1.0)
            loss = loss_ce + anchor_w * loss_neg_anc + anc_hit_w * loss_hit_anc + l2_delta * loss_l2

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
            opt.step()

        vr = _eval_split(adapter, data, "val", device)
        if vr["est_seat_round_gain"] > best_score and vr["anchor_agree_pct"] >= 97.5 and vr["full_other_pct"] < 4.0:
            best_score = vr["est_seat_round_gain"]
            best_state = copy.deepcopy(adapter.state_dict())
            best_ep = ep

    if best_state is not None:
        adapter.load_state_dict(best_state)
    return adapter, best_ep, _eval_split(adapter, data, "val", device)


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

    from gymj.v4_actor import upgrade_v4_actor_with_early_discard_adapter
    from gymj.v4_agent import load_v4_actor_checkpoint, save_v4_actor_checkpoint

    cache_path = replay_dir / "train_cache_sh23_v3.pt"
    if cache_path.exists():
        print(f"Loading cached sh23 features from {cache_path} ...", flush=True)
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        data = _extract_cached_dataset(replay_dir, base_model, device)
        torch.save(data, cache_path)
        print(f"Saved sh23 feature cache to {cache_path}", flush=True)

    base_actor, _ = load_v4_actor_checkpoint(base_model, device=device)

    configs = [
        {"lr": 2e-3, "wd": 1e-2, "l2_delta": 0.05, "anchor_w": 0.25, "anc_hit_w": 0.50, "cap_gain": 15.0, "epochs": 35},
        {"lr": 2e-3, "wd": 2e-2, "l2_delta": 0.10, "anchor_w": 0.40, "anc_hit_w": 1.00, "cap_gain": 15.0, "epochs": 35},
        {"lr": 1e-3, "wd": 2e-2, "l2_delta": 0.15, "anchor_w": 0.50, "anc_hit_w": 1.50, "cap_gain": 15.0, "epochs": 40},
        {"lr": 1e-3, "wd": 5e-2, "l2_delta": 0.05, "anchor_w": 0.30, "anc_hit_w": 0.80, "cap_gain": 10.0, "epochs": 40},
        {"lr": 3e-3, "wd": 1e-2, "l2_delta": 0.02, "anchor_w": 0.15, "anc_hit_w": 0.40, "cap_gain": 15.0, "epochs": 30},
    ]

    best_cfg, best_adapter, best_val, best_ep = None, None, None, 0
    print("\n=== Hyperparameter search on Val split (strictly grouped by episode_seed) ===", flush=True)
    for i, cfg in enumerate(configs):
        adapter, ep, vr = _train_one(
            data,
            base_actor,
            hidden_dim=args.hidden_dim,
            lr=cfg["lr"],
            wd=cfg["wd"],
            l2_delta=cfg["l2_delta"],
            anchor_w=cfg["anchor_w"],
            anc_hit_w=cfg["anc_hit_w"],
            cap_gain=cfg["cap_gain"],
            epochs=cfg["epochs"],
            batch_size=256,
            device=device,
            seed=20261206 + i * 29,
        )
        print(
            f"  cfg#{i} (lr={cfg['lr']}, l2={cfg['l2_delta']}, anc={cfg['anchor_w']}, hit={cfg['anc_hit_w']}) "
            f"ep={ep:2d} | Val est_seat={vr['est_seat_round_gain']:+.4f} "
            f"(flip={vr['pair_flip_pct']:.1f}%, other={vr['full_other_pct']:.1f}%, anc={vr['anchor_agree_pct']:.2f}%)",
            flush=True,
        )
        if best_val is None or vr["est_seat_round_gain"] > best_val["est_seat_round_gain"]:
            best_cfg, best_adapter, best_val, best_ep = cfg, adapter, vr, ep

    train_res = _eval_split(best_adapter, data, "train", device)
    test_res = _eval_split(best_adapter, data, "test", device)

    print(f"\n=== Best config (ep={best_ep}): {best_cfg} ===", flush=True)
    for res in (train_res, best_val, test_res):
        print(
            f"\n[{res['split'].upper()}] n={res['n']} | flip={res['pair_flip_pct']:.1f}% | "
            f"full27(orig={res['full_orig_pct']:.1f}%, alt={res['full_alt_pct']:.1f}%, other={res['full_other_pct']:.1f}%) | "
            f"anchor_agree={res['anchor_agree_pct']:.2f}% | est_seat_round_gain={res['est_seat_round_gain']:+.4f}",
            flush=True,
        )
        for sname, st in res["slices"].items():
            print(f"  {sname:24s} (n={st['n']:4d}): flip={st['flip_pct']:5.1f}% | ev_gain={st['ev_gain']:+.3f}", flush=True)

    upgraded = upgrade_v4_actor_with_early_discard_adapter(base_actor, hidden_dim=args.hidden_dim)
    upgraded.early_discard_adapter.load_state_dict(best_adapter.state_dict(), strict=True)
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
    (out_dir / "train_summary.json").write_text(
        json.dumps({
            "output_model": str(out_ckpt),
            "output_sha256": out_sha,
            "best_cfg": best_cfg,
            "best_epoch": best_ep,
            "train": train_res,
            "val": best_val,
            "test": test_res,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved upgraded model to {out_ckpt} (SHA256={out_sha})", flush=True)


if __name__ == "__main__":
    main()
