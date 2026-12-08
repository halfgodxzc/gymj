"""Collect 20,000 greedy 4-seat selfplay games of pon-v1 (4CD8AE94) on GPU and record
compact public-state tensors + exact God-mode opponent legal Ron wait masks (27-bit)
for training and evaluating OpponentWaitNet.

Every saved feature maps 1:1 to fields already present in V4TensorBatch so any trained
OpponentWaitNet can be plugged directly into V4Actor.forward() at full GPU batch speed.
"""
from __future__ import annotations

import argparse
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
_TSUMO = 83
_RON = 84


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


def _extract_opp_labels(arena, self_p: int, feat, gymj):
    """Return (ron_masks[3], big_ron_masks[3], tenpai_masks[3], is_hot_int)."""
    ObsEnc = gymj.ObservationEncoder
    PrivPat = gymj.PrivilegedPatternEncoder

    ron_masks = [0, 0, 0]
    big_masks = [0, 0, 0]
    tenpai_masks = [0, 0, 0]
    opp_waits = []
    for rel in (1, 2, 3):
        opp_id = (self_p + rel) % 4
        wmask = int(ObsEnc.encode(arena, opp_id).waits)
        tenpai_masks[rel - 1] = wmask
        if wmask != 0:
            opp_waits.append((rel, wmask))

    is_hot = 0
    if opp_waits:
        pp = PrivPat.encode(arena, self_p)
        try:
            is_hot = 1 if int(pp.progress.hot_discard_player) == 0 else 0
        except Exception:
            is_hot = 0
        players = feat.public_state.players
        for rel, wmask in opp_waits:
            pl = players[rel]
            opp_ready = int(feat.observation.ready_kinds[rel]) != 0 or bool(pl.known_tenpai_status)
            opp_bean = sum(int(x) for x in pl.bean_type_counts) > 0
            has_passport = bool(is_hot) or opp_ready or opp_bean
            wvals = pp.player_patterns[rel].wait_values
            rm = 0
            bm = 0
            for t in range(27):
                if not ((wmask >> t) & 1):
                    continue
                pts = int(wvals[t].base_hu_points)
                if has_passport or pts >= 10:
                    rm |= (1 << t)
                    if pts >= 10 or is_hot or opp_ready:
                        bm |= (1 << t)
            ron_masks[rel - 1] = rm
            big_masks[rel - 1] = bm
    else:
        # Check hot_discard_player quickly when no opp tenpai (for accurate is_hot feature)
        # Note: hot cannon only occurs immediately after a replacement draw (rare)
        if feat.progress.last_draw_kind.name == "REPLACEMENT":
            pp = PrivPat.encode(arena, self_p)
            try:
                is_hot = 1 if int(pp.progress.hot_discard_player) == 0 else 0
            except Exception:
                is_hot = 0
    return ron_masks, big_masks, tenpai_masks, is_hot


def _collect_batch_worker(seeds: list[int], sample_stride: int, env, eval_features):
    gymj = env.gymj
    ActionEncoder = gymj.ActionEncoder
    DecisionFeatureEncoder = gymj.DecisionFeatureEncoder

    games = []
    for seed in seeds:
        ar = gymj.Arena(seed=seed, dealer=seed % 4)
        ar.start_round()
        games.append({"seed": seed, "arena": ar, "disc_idx": 0})

    # Pre-collect rows as compact Python lists -> convert to numpy at end of batch
    rec_seed = []
    rec_wall = []
    rec_hot = []
    rec_self_hand = []
    rec_all_vis = []
    rec_dtiles = []
    rec_dplayers = []
    rec_dcalled = []
    rec_dlen = []
    rec_opp_river = []
    rec_opp_called = []
    rec_opp_meld = []
    rec_opp_sum = []
    rec_opp_ready = []
    rec_ron_mask = []
    rec_big_mask = []
    rec_tenpai_mask = []
    rec_champ_act = []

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
                    ar.submit_action(enc.action_at(ids[0]))
                else:
                    feat = DecisionFeatureEncoder.encode(ar, p)
                    pending.append((g, p, enc, ids, feat))
                    next_active.append(g)
                    break
        if pending:
            all_logits = eval_features([row[4] for row in pending])
            for (g, p, enc, ids, feat), logits in zip(pending, all_logits):
                choice = int(np.argmax(logits))
                assert enc.is_legal(choice)

                # Record discard decisions (excluding Hu-available states)
                if 0 <= choice < 27 and (_TSUMO not in ids) and (_RON not in ids):
                    g["disc_idx"] += 1
                    wall_rem = int(feat.observation.wall_remaining)
                    # Always sample mid/late/threat states at 1/sample_stride; skip very early wall>56 at 4x stride
                    should_take = (
                        (g["disc_idx"] % sample_stride == 0)
                        if wall_rem <= 56
                        else (g["disc_idx"] % (sample_stride * 4) == 0)
                    )
                    if should_take:
                        ron_m, big_m, tenp_m, is_hot = _extract_opp_labels(g["arena"], p, feat, gymj)
                        obs = feat.observation
                        players = feat.public_state.players

                        # Chronological discard river (up to 72 events, relative seat 0..3)
                        dtiles = np.full(72, 27, dtype=np.uint8)
                        dplayers = np.full(72, 4, dtype=np.uint8)
                        dcalled = np.zeros(72, dtype=np.uint8)
                        dc = min(int(obs.discard_count), 72)
                        discs = obs.discards
                        for k in range(dc):
                            ev = discs[k]
                            dtiles[k] = int(ev.tile)
                            dplayers[k] = int(ev.relative_actor)
                            dcalled[k] = 1 if bool(ev.was_called) else 0

                        opp_river = np.zeros((3, 27), dtype=np.uint8)
                        opp_called = np.zeros((3, 27), dtype=np.uint8)
                        opp_meld = np.zeros((3, 27), dtype=np.uint8)
                        opp_sum = np.zeros((3, 15), dtype=np.float16)
                        opp_ready = np.zeros(3, dtype=np.uint8)
                        for rel in (1, 2, 3):
                            pl = players[rel]
                            r_idx = rel - 1
                            opp_river[r_idx] = np.asarray(pl.river_counts, dtype=np.uint8)
                            opp_called[r_idx] = np.asarray(pl.called_discard_counts, dtype=np.uint8)
                            opp_meld[r_idx] = np.asarray(pl.meld_tile_counts, dtype=np.uint8)
                            opp_ready[r_idx] = int(obs.ready_kinds[rel])
                            opp_sum[r_idx] = np.asarray(
                                [
                                    *(float(v) / 4.0 for v in pl.meld_type_counts),
                                    *(float(v) / 4.0 for v in pl.bean_type_counts),
                                    float(pl.discard_count) / 72.0,
                                    float(pl.meld_count) / 4.0,
                                    float(pl.fixed_chicken_count) / 8.0,
                                    float(pl.known_tenpai_status),
                                    float(pl.signed_fixed_chicken_count) / 8.0,
                                    float(pl.chongfeng_chicken_count),
                                    float(pl.responsibility_chicken_given_count),
                                    float(pl.responsibility_chicken_received_count),
                                ],
                                dtype=np.float16,
                            )

                        rec_seed.append(g["seed"])
                        rec_wall.append(wall_rem)
                        rec_hot.append(is_hot)
                        rec_self_hand.append(np.asarray(obs.hand_counts, dtype=np.uint8))
                        rec_all_vis.append(np.asarray(obs.visible_counts, dtype=np.uint8))
                        rec_dtiles.append(dtiles)
                        rec_dplayers.append(dplayers)
                        rec_dcalled.append(dcalled)
                        rec_dlen.append(dc)
                        rec_opp_river.append(opp_river)
                        rec_opp_called.append(opp_called)
                        rec_opp_meld.append(opp_meld)
                        rec_opp_sum.append(opp_sum)
                        rec_opp_ready.append(opp_ready)
                        rec_ron_mask.append(ron_m)
                        rec_big_mask.append(big_m)
                        rec_tenpai_mask.append(tenp_m)
                        rec_champ_act.append(choice)

                g["arena"].submit_action(enc.action_at(choice))
        active = next_active

    if not rec_seed:
        return None
    return {
        "seed": np.asarray(rec_seed, dtype=np.int32),
        "wall_rem": np.asarray(rec_wall, dtype=np.uint8),
        "is_hot": np.asarray(rec_hot, dtype=np.uint8),
        "self_hand": np.stack(rec_self_hand, axis=0),
        "all_vis": np.stack(rec_all_vis, axis=0),
        "discard_tiles": np.stack(rec_dtiles, axis=0),
        "discard_players": np.stack(rec_dplayers, axis=0),
        "discard_called": np.stack(rec_dcalled, axis=0),
        "discard_len": np.asarray(rec_dlen, dtype=np.uint8),
        "opp_river": np.stack(rec_opp_river, axis=0),
        "opp_called": np.stack(rec_opp_called, axis=0),
        "opp_meld": np.stack(rec_opp_meld, axis=0),
        "opp_sum": np.stack(rec_opp_sum, axis=0),
        "opp_ready": np.stack(rec_opp_ready, axis=0),
        "opp_ron_mask": np.asarray(rec_ron_mask, dtype=np.uint32),
        "opp_big_mask": np.asarray(rec_big_mask, dtype=np.uint32),
        "opp_tenpai_mask": np.asarray(rec_tenpai_mask, dtype=np.uint32),
        "champ_act": np.asarray(rec_champ_act, dtype=np.uint8),
    }


def _worker_proc(wid, runtime_dir, shm_name, specs, sample_stride, req_queue, resp_conn):
    for p in (str(_SCRIPTS_DIR), str(Path(runtime_dir).resolve())):
        if p not in sys.path:
            sys.path.insert(0, p)
    import fast_v4_numpy as fvn

    env = fvn.load_runtime_no_torch(runtime_dir)
    shm = shared_memory.SharedMemory(name=shm_name)
    views = _shm_views(shm.buf, specs)

    def eval_features(feats):
        n = len(feats)
        max_b = next(iter(views.values())).shape[0]
        if n <= max_b:
            fvn.fill_v4_views(feats, views, env)
            req_queue.put(("infer", wid, n))
            return resp_conn.recv()
        out = None
        pos = 0
        while pos < n:
            chunk = feats[pos : pos + max_b]
            k = len(chunk)
            fvn.fill_v4_views(chunk, views, env)
            req_queue.put(("infer", wid, k))
            lc = resp_conn.recv()
            if out is None:
                out = np.empty((n, lc.shape[1]), dtype=np.float32)
            out[pos : pos + k] = lc
            pos += k
        return out

    try:
        while True:
            seeds = resp_conn.recv()
            if seeds is None:
                break
            chunk = _collect_batch_worker(seeds, sample_stride, env, eval_features)
            req_queue.put(("done", wid, (len(seeds), chunk)))
    except BaseException:
        import traceback
        req_queue.put(("error", wid, traceback.format_exc()))
        raise
    finally:
        req_queue.put(("exit", wid, 0))
        shm.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", default=str(Path(__file__).resolve().parents[1] / "python"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--games", type=int, default=20000)
    parser.add_argument("--seed-base", type=int, default=61000000)
    parser.add_argument("--sample-stride", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-games", type=int, default=125)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _bind_runtime(args.runtime)

    import torch
    from gymj._gymj import Arena, DecisionFeatureEncoder
    from gymj.v4_agent import V4Agent
    from gymj.v4_features import V4TensorBatch, tensorize_v4_decisions

    t0 = time.perf_counter()
    torch.set_num_threads(2)
    model_path = Path(args.model)
    model_sha = _sha256_file(model_path)
    actor = V4Agent.from_checkpoint(str(model_path), device="cuda", greedy=True).actor.eval()
    print(f"Collecting {args.games:,} games of {model_path.name} ({model_sha[:12]}), stride={args.sample_stride} ...", flush=True)

    probe = Arena(seed=1, dealer=0)
    probe.start_round()
    sb = tensorize_v4_decisions([DecisionFeatureEncoder.encode(probe, int(probe.current_decision().player))])
    max_batch = max(args.batch_games * 2, 256)
    specs, shm_size = _build_shm_layout(sb, max_batch)

    all_seeds = [args.seed_base + i for i in range(args.games)]
    batches = [all_seeds[i : i + args.batch_games] for i in range(0, len(all_seeds), args.batch_games)]
    b_iter = iter(batches)

    ctx = mp.get_context("spawn")
    req_queue = ctx.Queue()
    shms, views_by_worker, send_conns, procs = [], [], [], []
    chunks = []
    games_done = 0
    rows_done = 0

    try:
        for wid in range(args.workers):
            shm = shared_memory.SharedMemory(create=True, size=shm_size)
            shms.append(shm)
            views_by_worker.append(_shm_views(shm.buf, specs))
            recv_conn, send_conn = ctx.Pipe(duplex=False)
            send_conns.append(send_conn)
            proc = ctx.Process(
                target=_worker_proc,
                args=(wid, str(args.runtime), shm.name, specs, args.sample_stride, req_queue, recv_conn),
            )
            proc.start()
            recv_conn.close()
            procs.append(proc)
            send_conn.send(next(b_iter, None))

        alive = args.workers
        while alive > 0:
            kind, wid, payload = req_queue.get()
            if kind == "infer":
                pending = [(wid, payload)]
                while len(pending) < args.workers:
                    try:
                        m2 = req_queue.get_nowait()
                    except Exception:
                        break
                    if m2[0] == "infer":
                        pending.append((m2[1], m2[2]))
                    elif m2[0] == "done":
                        ng, ch = m2[2]
                        games_done += ng
                        if ch is not None:
                            chunks.append(ch)
                            rows_done += len(ch["seed"])
                        send_conns[m2[1]].send(next(b_iter, None))
                    elif m2[0] == "exit":
                        alive -= 1
                    elif m2[0] == "error":
                        raise RuntimeError(f"worker {m2[1]} failed:\n{m2[2]}")

                if len(pending) == 1:
                    w0, n0 = pending[0]
                    vw = views_by_worker[w0]
                    tb = V4TensorBatch(**{k: torch.from_numpy(vw[k][:n0]).to("cuda", non_blocking=True) for k, _, _, _ in specs})
                    with torch.inference_mode():
                        logits = actor(tb).cpu().numpy()
                    send_conns[w0].send(logits)
                else:
                    tb = V4TensorBatch(**{
                        k: torch.from_numpy(np.concatenate([views_by_worker[w][k][:n] for w, n in pending], axis=0)).to("cuda", non_blocking=True)
                        for k, _, _, _ in specs
                    })
                    with torch.inference_mode():
                        logits = actor(tb).cpu().numpy()
                    off = 0
                    for w, n in pending:
                        send_conns[w].send(logits[off : off + n])
                        off += n
            elif kind == "done":
                ng, ch = payload
                games_done += ng
                if ch is not None:
                    chunks.append(ch)
                    rows_done += len(ch["seed"])
                if games_done % 2000 < ng or games_done == args.games:
                    dt = max(time.perf_counter() - t0, 1e-6)
                    print(f"  collected {games_done:,}/{args.games:,} games ({games_done/dt:.1f} g/s, rows={rows_done:,})", flush=True)
                send_conns[wid].send(next(b_iter, None))
            elif kind == "exit":
                alive -= 1
            elif kind == "error":
                raise RuntimeError(f"worker {wid} failed:\n{payload}")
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

    merged = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}
    n_rows = len(merged["seed"])
    any_ron = (merged["opp_ron_mask"] != 0).any(axis=1)
    opp_ron_rate = float((merged["opp_ron_mask"] != 0).mean())
    opp_tenp_rate = float((merged["opp_tenpai_mask"] != 0).mean())
    champ_deals_in = np.array([
        bool(((int(rm[0]) | int(rm[1]) | int(rm[2])) >> int(a)) & 1)
        for rm, a in zip(merged["opp_ron_mask"], merged["champ_act"])
    ])

    npz_path = out_dir / "opp_wait_dataset.npz"
    np.savez(npz_path, **merged)
    dt = time.perf_counter() - t0
    meta = {
        "model": str(model_path),
        "model_sha256": model_sha,
        "games": args.games,
        "seed_base": args.seed_base,
        "sample_stride": args.sample_stride,
        "rows": int(n_rows),
        "opp_instances": int(n_rows * 3),
        "seconds": round(dt, 1),
        "any_opp_has_ron_pct": round(100.0 * float(any_ron.mean()), 2),
        "per_opp_has_ron_pct": round(100.0 * opp_ron_rate, 2),
        "per_opp_tenpai_pct": round(100.0 * opp_tenp_rate, 2),
        "champ_act_deals_in_pct": round(100.0 * float(champ_deals_in.mean()), 3),
        "npz_mb": round(npz_path.stat().st_size / (1024 * 1024), 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nDONE in {dt:.1f}s! Saved {npz_path} ({meta['npz_mb']} MB)", flush=True)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
