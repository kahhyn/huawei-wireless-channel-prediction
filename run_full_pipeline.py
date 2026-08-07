#!/usr/bin/env python3
"""V10 Full Pipeline — reproduce everything from competition raw data.

Usage:
  python run_full_pipeline.py --data-dir <path> [--device auto]

Input files in --data-dir:
  Round1_Train_Pos.npy, Round1_Train_Channel.npy,
  Round1_Test_Pos.npy, Round1_Map.ply, Round1_Setup.json
"""

from __future__ import annotations

import argparse, json, sys, time, random, os
from pathlib import Path
from typing import Any
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# ============================================================================
# CLI
# ============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="V10 Full Pipeline")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=20260801)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    return p.parse_args()


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch; torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    except ImportError: pass


D = 24576
DELAY_INDICES = np.asarray([*range(183, 192), *range(0, 15)], dtype=np.int64)


# ============================================================================
# Step 1: Prepare data from raw files
# ============================================================================
def step_prepare(args) -> dict:
    """One-step: check data + transform + split + save everything."""
    from wireless_baseline.transforms import channel_to_normalized_target_np

    data = args.data_dir
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    manifest_path = run / "manifest.json"
    if manifest_path.exists():
        print("  manifest.json exists — data already prepared, skipping")
        with open(manifest_path) as f: return json.load(f)

    # Verify inputs
    for name in ["Round1_Train_Pos.npy", "Round1_Train_Channel.npy",
                 "Round1_Test_Pos.npy", "Round1_Map.ply", "Round1_Setup.json"]:
        if not (data / name).exists():
            raise FileNotFoundError(f"{name} not found in {data}")

    train_pos = np.load(data / "Round1_Train_Pos.npy", allow_pickle=False)
    train_ch = np.load(data / "Round1_Train_Channel.npy", mmap_mode="r", allow_pickle=False)
    test_pos = np.load(data / "Round1_Test_Pos.npy", allow_pickle=False)
    with open(data / "Round1_Setup.json") as f:
        setup = json.load(f)

    bs_position = setup["X"]  # [50.0, 0.0, 25.0]
    N = min(len(train_pos), train_ch.shape[0])
    print(f"  {N} training samples, BS at {bs_position}")

    # Fixed split: 1600 train / 400 val
    rng = np.random.RandomState(20260731)
    indices = rng.permutation(N)
    train_indices = indices[:1600].astype(np.int32)
    val_indices = indices[1600:2000].astype(np.int32)
    np.savez(run / "split.npz",
             original_indices=np.arange(N, dtype=np.int64),
             train_indices=train_indices, val_indices=val_indices)

    # Normalized targets
    print("  Computing angle-delay transform (this takes 2-3 min)...")
    targets = np.zeros((N, D * 2), dtype=np.float32)
    log_rms_arr = np.zeros(N, dtype=np.float32)
    t0 = time.time()
    for start in range(0, N, 4):
        stop = min(N, start + 4)
        ch_batch = np.array(train_ch[start:stop])
        tgt_batch, lr_batch, _ = channel_to_normalized_target_np(ch_batch, DELAY_INDICES)
        targets[start:stop] = tgt_batch
        log_rms_arr[start:stop] = lr_batch
        if (stop) % 400 == 0:
            print(f"    {stop}/{N} ({time.time()-t0:.0f}s)")
    print(f"  Done in {time.time()-t0:.0f}s")

    np.save(run / "positions.npy", train_pos[:N].astype(np.float64))
    np.save(run / "targets.npy", targets)
    np.save(run / "log10_rms.npy", log_rms_arr)

    manifest = {
        "project_root": str(data.resolve()),
        "bs_position": bs_position, "n_samples": N,
        "num_train": 1600, "num_validation": 400,
        "delay_indices": DELAY_INDICES.tolist(),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "channel_shape": [2000, 256, 4, 192],
        "channel_dtype": "complex64",
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"  Data prepared in {run}")
    return manifest


# ============================================================================
# Step 2: Train v2 backbone
# ============================================================================
def step_train_v2(args) -> dict:
    from wireless_baseline.residual_pipeline import train_idw_residual

    device = _get_device(args)
    print(f"  Training v2 k=8, epochs={args.epochs}, device={device}")
    t0 = time.time()
    result = train_idw_residual(
        args.run_dir,
        k=8, device_requested=device, seed=args.seed,
        hidden_dim=48, cell_dim=32, max_logit_residual=0.75,
        epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.lr, weight_decay=1e-6,
        nmse_guard_weight=0.01, residual_regularization=1e-3,
        patience=40, print_every=10,
    )
    print(f"  Done in {time.time()-t0:.0f}s")
    return result


# ============================================================================
# Step 3: Cache v2 predictions + geometry + phase + scale
# ============================================================================
def step_cache_all(args) -> dict:
    """Cache v2 predictions, extract geometry, fit phase, fit scale."""
    from wireless_baseline.robust_map_pipeline import fit_robust_residual_map
    from wireless_baseline.pointcloud_gate_pipeline import prepare_pointcloud_geometry
    from wireless_baseline.global_phase_pipeline import fit_global_phase_predictors
    from wireless_baseline.confidence_scale_pipeline import fit_confidence_scale

    run = args.run_dir
    data = args.data_dir
    device = _get_device(args)

    # 3a: v2 cache
    ckpt = _find_checkpoint(run, args.seed)
    if not (run / "v2_base_targets.npy").exists():
        print("  [3a] Caching v2 predictions...")
        t0 = time.time()
        fit_robust_residual_map(
            run, backbone_checkpoint=ckpt, k=8, rank=128,
            device_requested=device, seed=args.seed, niter=3, oversample=10,
            batch_size=args.batch_size, power_clip=4.0,
            outage_threshold=1e-12, outage_probability_threshold=0.01,
            permutation_seed=20260817,
        )
        print(f"  Done in {time.time()-t0:.0f}s")
    else:
        print("  [3a] v2 cache exists, skipping")

    # 3b: Geometry
    if not (run / "pointcloud_geometry_v9.npz").exists():
        print("  [3b] Extracting point cloud geometry...")
        t0 = time.time()
        prepare_pointcloud_geometry(
            run, pointcloud_path=data / "Round1_Map.ply",
            line_step=0.5, obstruction_threshold=0.5,
            wall_normal_z_threshold=0.55,
        )
        print(f"  Done in {time.time()-t0:.0f}s")
    else:
        print("  [3b] Geometry exists, skipping")

    # 3c: Phase
    if not (run / "global_phase_predictor_v8.json").exists():
        print("  [3c] Fitting distance phase...")
        t0 = time.time()
        fit_global_phase_predictors(
            run, seed=20260810, permutation_seed=20260811,
            device_requested=device, inner_validation_fraction=0.2,
            k_max=300.0, k_step=0.05, epochs=60, batch_size=8,
            learning_rate=3e-4, weight_decay=1e-6, patience=20,
        )
        print(f"  Done in {time.time()-t0:.0f}s")
    else:
        print("  [3c] Phase model exists, skipping")

    # 3d: Scale
    if not (run / "confidence_scale_v10.npz").exists():
        print("  [3d] Fitting confidence scale...")
        t0 = time.time()
        fit_confidence_scale(
            run, seed=20260816, permutation_seed=20260817,
            inner_validation_fraction=0.2, k_max=300.0, k_step=0.05,
            scale_floor=0.1, scale_ceiling=1.2,
        )
        print(f"  Done in {time.time()-t0:.0f}s")
    else:
        print("  [3d] Scale model exists, skipping")

    return {"checkpoint": str(ckpt)}


# ============================================================================
# Step 4: Evaluate on validation set
# ============================================================================
def step_evaluate(args) -> dict:
    from wireless_baseline.confidence_scale_pipeline import evaluate_confidence_scale

    run = args.run_dir
    print("  Evaluating on 400 validation positions...")
    t0 = time.time()
    evaluate_confidence_scale(run, batch_size=args.batch_size, limit=0)
    print(f"  Done in {time.time()-t0:.0f}s")

    # Find and print results
    import glob
    pattern = str(run / "metrics_confidence-scale-v10-pointcloud-ridge-scale.json")
    matches = sorted(Path(p).name for p in glob.glob(str(run / "metrics_confidence*.json")))
    for mf in matches:
        path = run / mf
        if "pointcloud-ridge-scale" in mf and "shuffled" not in mf:
            with open(path) as f:
                m = json.load(f)
            print(f"\n  V10 Validation: {mf}")
            print(f"    PAS:       {m['C1_PAS_cosine']:.6f}")
            print(f"    PDP:       {m['C2_PDP_cosine']:.6f}")
            print(f"    NMSE:      {m['C3_global_NMSE']:.6f}")
            print(f"    Composite: {m['composite_score']:.6f}")
            return m
    print("  (metrics files not found — check log for details)")
    return {}


# ============================================================================
# Step 5: Generate submission variants
# ============================================================================
def step_submit(args) -> dict:
    """Generate 6 submission variants for 500 test positions."""
    from wireless_baseline.local_neural import (
        nearest_external_neighbours, nearest_training_neighbours,
        local_pair_features, normalize_pair_features,
    )
    from wireless_baseline.transforms import normalized_target_to_channel_np
    from wireless_baseline.residual_pipeline import _load_residual_model
    from wireless_baseline.pointcloud_gate_pipeline import _read_binary_pointcloud
    from scipy.spatial import cKDTree

    run = args.run_dir
    data = args.data_dir
    out_dir = run / "submissions"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _get_device(args)

    # Load
    print("Loading data...")
    positions = np.load(run / "positions.npy", allow_pickle=False)
    targets = np.load(run / "targets.npy", allow_pickle=False)
    log_rms = np.load(run / "log10_rms.npy", allow_pickle=False)
    split = np.load(run / "split.npz", allow_pickle=False)
    train_idx = split["train_indices"].copy()
    with open(run / "manifest.json") as f:
        bs = np.asarray(json.load(f)["bs_position"], dtype=np.float64)
    cv10 = np.load(run / "confidence_scale_v10.npz", allow_pickle=False)
    v2_tgt = np.load(run / "v2_base_targets.npy", allow_pickle=False)
    v2_log = np.load(run / "v2_base_log10_rms.npy", allow_pickle=False)
    geo_feat = np.load(run / "pointcloud_geometry_v9.npz", allow_pickle=False)["features"]

    test_pos = np.load(data / "Round1_Test_Pos.npy", allow_pickle=False)
    test_pos = np.asarray(test_pos[:500], dtype=np.float64)
    all_ranges = np.linalg.norm(positions - bs.reshape(1, 3), axis=1)

    # Test point cloud features
    print("Extracting test point cloud features...")
    cloud, _ = _read_binary_pointcloud((data / "Round1_Map.ply").resolve())
    xyz_pc = np.ascontiguousarray(cloud[:, :3], dtype=np.float64)
    n_pc = np.ascontiguousarray(cloud[:, 3:6], dtype=np.float32)
    tree_pc = cKDTree(xyz_pc, leafsize=32)
    wall_xyz = xyz_pc[np.abs(n_pc[:, 2]) < 0.55]
    wall_tree = cKDTree(wall_xyz, leafsize=32)
    test_pc = np.zeros((500, 8), dtype=np.float32)
    for row in range(500):
        rx = test_pos[row]; rv = rx - bs
        d = float(np.linalg.norm(rv))
        mb = min(4.0, 0.2 * d); mr = min(1.0, 0.1 * d)
        cnt = max(2, int(np.ceil(max(d - mb - mr, 0.5) / 0.5)) + 1)
        fracs = np.linspace(mb / max(d, 1e-9), 1.0 - mr / max(d, 1e-9), cnt)
        samples = bs[None, :] + fracs[:, None] * rv[None, :]
        clearance, _ = tree_pc.query(samples, k=1, workers=-1)
        hit = np.flatnonzero(clearance < 0.5)
        nw, _ = wall_tree.query(rx, k=1, workers=-1)
        test_pc[row] = [np.min(clearance), np.mean(clearance < 0.3),
            np.mean(clearance < 0.5), float(len(hit) > 0),
            float(fracs[hit[0]]) if len(hit) else 1.0, nw,
            wall_tree.query_ball_point(rx, 5.0, return_length=True),
            wall_tree.query_ball_point(rx, 10.0, return_length=True)]
        if (row + 1) % 100 == 0: print(f"  {row+1}/500")

    # v2 backbone
    print("Computing v2 backbone predictions...")
    import torch
    ckpt = _find_checkpoint(run, args.seed)
    model, selected = _load_residual_model(ckpt, device)
    k = int(selected["k"])
    ngh, dist = nearest_external_neighbours(positions, test_pos,
                                              np.arange(len(positions), dtype=np.int64), k)
    pair_raw = local_pair_features(positions, test_pos, ngh, bs.astype(np.float32))
    pair_feat = normalize_pair_features(pair_raw,
        np.asarray(selected["feature_mean"], dtype=np.float32),
        np.asarray(selected["feature_std"], dtype=np.float32))
    v2_c = np.zeros((500, D), dtype=np.complex64)
    v2_l = np.zeros(500, dtype=np.float32)
    for start in range(0, 500, 16):
        stop = min(500, start + 16)
        with torch.no_grad():
            tt, pt, _ = model(
                torch.from_numpy(np.array(targets[ngh[start:stop]], copy=True)).to(device),
                torch.from_numpy(np.array(pair_feat[start:stop], copy=True)).to(device),
                torch.from_numpy(np.array(dist[start:stop], copy=True)).to(device),
                torch.from_numpy(np.array(log_rms[ngh[start:stop]], copy=True)).to(device))
        v2_c[start:stop] = (tt[:, :D] + 1j * tt[:, D:]).cpu().numpy().astype(np.complex64)
        v2_l[start:stop] = pt.cpu().numpy().astype(np.float32)

    # Common
    anc = ngh[:, 0]
    dr = (np.linalg.norm(test_pos - bs.reshape(1, 3), axis=1) - all_ranges[anc]).astype(np.float64)
    basic = np.stack([np.linalg.norm(test_pos - bs.reshape(1, 3), axis=1),
        np.linalg.norm(test_pos - positions[anc], axis=1), np.abs(dr)], 1).astype(np.float32)
    test_feat = np.concatenate([basic, test_pc], 1)
    v10_k = float(cv10["radial_k"])
    v10_bias = complex(float(cv10["radial_bias"][0]), float(cv10["radial_bias"][1]))
    v10_phase = np.exp(1j * v10_k * dr) * v10_bias
    normed = (test_feat - cv10["point_mean"]) / np.maximum(cv10["point_std"], 1e-8)
    raw_s = normed @ cv10["point_coefficient"] + float(cv10["point_intercept"])

    def _ch(pred_c, phase, scale, pred_log):
        N = len(pred_c); r = np.zeros((N, 256, 4, 192), dtype=np.complex64)
        for i in range(N):
            pc = pred_c[i] * phase[i] * scale[i]
            pf = np.concatenate([pc.real, pc.imag]).astype(np.float32)
            r[i] = normalized_target_to_channel_np(pf[None, :], float(pred_log[i]), DELAY_INDICES)[0]
        return r

    def _save(arr, name):
        assert arr.shape == (500, 256, 4, 192) and arr.dtype == np.complex64
        assert np.isfinite(arr.real).all() and np.isfinite(arr.imag).all()
        p = out_dir / f"Round1_Test_Channel_{name}.npy"
        np.save(p, arr); print(f"  -> {p.name}")

    # A: v10 default
    print("\nA: v10 default")
    sA = np.clip(raw_s, float(cv10["scale_floor"]), float(cv10["scale_ceiling"])).astype(np.float32)
    _save(_ch(v2_c, v10_phase, sA, v2_l), "A_v10_default")

    # B: no scale
    print("B: no scale")
    _save(_ch(v2_c, v10_phase, np.ones(500, dtype=np.float32), v2_l), "B_no_scale")

    # C: ceil=2.0
    print("C: relaxed ceiling")
    _save(_ch(v2_c, v10_phase, np.clip(raw_s, float(cv10["scale_floor"]), 2.0).astype(np.float32), v2_l), "C_ceil2")

    # D: no floor
    print("D: no floor")
    _save(_ch(v2_c, v10_phase, np.clip(raw_s, 0.0, float(cv10["scale_ceiling"])).astype(np.float32), v2_l), "D_no_floor")

    # E: pure IDW
    print("E: pure IDW (computing training IDW + phase + scale...)")
    e_c, e_l, e_ph, e_sc = _make_pure_idw(positions, targets, log_rms, train_idx, test_pos,
                                            ngh, dist, bs, all_ranges, geo_feat, test_feat)
    _save(_ch(e_c, e_ph, e_sc, e_l), "E_pure_idw")

    # F: ensemble
    print("F: ensemble")
    chF = np.zeros((500, 256, 4, 192), dtype=np.complex64)
    for i in range(500):
        pc_v = v2_c[i] * v10_phase[i] * sA[i]
        pf = np.concatenate([pc_v.real, pc_v.imag]).astype(np.float32)
        cv = normalized_target_to_channel_np(pf[None, :], float(v2_l[i]), DELAY_INDICES)[0]
        pc_i = e_c[i] * e_ph[i] * e_sc[i]
        pf = np.concatenate([pc_i.real, pc_i.imag]).astype(np.float32)
        ci = normalized_target_to_channel_np(pf[None, :], float(e_l[i]), DELAY_INDICES)[0]
        chF[i] = (0.5 * cv + 0.5 * ci).astype(np.complex64)
    _save(chF, "F_ensemble")

    print(f"\nAll 6 variants saved to {out_dir}")
    return {"output_dir": str(out_dir)}


def _make_pure_idw(positions, targets, log_rms, train_idx, test_pos, ngh, dist, bs, all_ranges, geo_feat, test_feat):
    """Pure IDW k=8 consensus + own phase + own scale."""
    from wireless_baseline.local_neural import nearest_training_neighbours

    _ftt = np.full(len(positions), -1, dtype=np.int64)
    _ftt[train_idx] = np.arange(len(train_idx), dtype=np.int64)
    tr_ngh_f, tr_dist = nearest_training_neighbours(
        positions, train_idx, candidate_indices=train_idx, k=8, exclude_same_index=True)
    tr_ngh = _ftt[tr_ngh_f]; tt = targets[train_idx]

    # Training IDW
    D = 24576
    tr_c = np.empty((len(train_idx), D), dtype=np.complex64)
    w_tr = 1.0 / np.maximum(tr_dist, 1e-6) ** 2; w_tr /= w_tr.sum(1, keepdims=True)
    for i in range(len(train_idx)):
        nc = tt[tr_ngh[i], :D] + 1j * tt[tr_ngh[i], D:]
        ph = np.ones(8, dtype=np.complex128)
        for _ in range(5):
            avg = np.sum(nc * ph[:, None], 0); avg /= max(np.linalg.norm(avg), 1e-30)
            cr = np.sum(np.conj(nc) * avg[None, :], 1); ph = cr / np.maximum(np.abs(cr), 1e-30)
        nc *= np.conj(ph)[:, None]; tr_c[i] = np.sum(nc * w_tr[i, :, None], 0).astype(np.complex64)

    # Fit phase
    ta = tr_ngh[:, 0]; taf = train_idx[ta]
    tdr = (all_ranges[train_idx] - all_ranges[taf]).astype(np.float64)
    tc = tt[:, :D] + 1j * tt[:, D:]
    cross = np.sum(np.conj(tr_c) * tc, 1); imp = np.abs(cross).astype(np.float64)
    pt = np.where(imp > 1e-30, cross / imp, 1.0 + 0j)
    cand = np.arange(-300, 0.01, 0.5, dtype=np.float64)
    bs_v, bk, bb = -float("inf"), 0.0, 1.0 + 0j
    W = imp * pt.astype(np.complex128)
    for s in range(0, len(cand), 512):
        v = cand[s:s + 512]; res = np.exp(-1j * v[:, None] * tdr[None, :]) @ W
        sc = np.abs(res); idx = int(np.argmax(sc))
        if float(sc[idx]) > bs_v: bs_v, bk, bb = float(sc[idx]), float(v[idx]), complex(res[idx] / abs(res[idx])) if abs(res[idx]) > 1e-30 else 1.0 + 0j

    # Fit scale
    tr_ph = tr_c * np.exp(1j * bk * tdr).astype(np.complex64)[:, None] * bb
    cs = np.real(np.sum(np.conj(tr_ph) * tc, 1)); pn2 = np.sum(np.abs(tr_ph) ** 2, 1)
    so = np.where(pn2 > 1e-30, cs / pn2, 0.0); st = np.clip(so, 0.1, 1.2)
    tr_basic = np.stack([all_ranges[train_idx],
        np.linalg.norm(positions[train_idx] - positions[taf], axis=1),
        np.abs(tdr)], 1).astype(np.float32)
    tr_pc8 = geo_feat[train_idx, :8].astype(np.float32)
    tr_feat = np.concatenate([tr_basic, tr_pc8], 1)
    X = np.asarray(tr_feat, dtype=np.float64); y = np.asarray(st, dtype=np.float64)
    wt = np.asarray(pn2, dtype=np.float64); mu, sg = np.mean(X, 0), np.std(X, 0); sg[sg < 1e-8] = 1.0
    Xn = (X - mu) / sg; Ds = np.column_stack([np.ones(len(X)), Xn])
    ws = np.maximum(wt / max(np.mean(wt), 1e-30), 1e-12)
    G = Ds.T @ (ws[:, None] * Ds); P = np.eye(Ds.shape[1]) * 10.0; P[0, 0] = 0.0
    try: cf = np.linalg.solve(G + P, Ds.T @ (ws * y))
    except: cf = np.linalg.lstsq(G + P, Ds.T @ (ws * y), rcond=None)[0]
    Xv = (np.asarray(test_feat, dtype=np.float32) - mu.astype(np.float32)) / sg.astype(np.float32)
    raw = float(cf[0]) + Xv @ cf[1:].astype(np.float32)
    e_sc = np.clip(raw, 0.1, 1.2).astype(np.float32)

    # Test IDW
    anc_t = ngh[:, 0]; dr_t = (np.linalg.norm(test_pos - bs.reshape(1, 3), axis=1) - all_ranges[anc_t]).astype(np.float64)
    e_ph = np.exp(1j * bk * dr_t) * bb
    val_c = np.empty((500, D), dtype=np.complex64)
    w_val = 1.0 / np.maximum(dist, 1e-6) ** 2; w_val /= w_val.sum(1, keepdims=True)
    for i in range(500):
        nc = targets[ngh[i], :D] + 1j * targets[ngh[i], D:]
        ph = np.ones(8, dtype=np.complex128)
        for _ in range(5):
            avg = np.sum(nc * ph[:, None], 0); avg /= max(np.linalg.norm(avg), 1e-30)
            cr = np.sum(np.conj(nc) * avg[None, :], 1); ph = cr / np.maximum(np.abs(cr), 1e-30)
        nc *= np.conj(ph)[:, None]; val_c[i] = np.sum(nc * w_val[i, :, None], 0).astype(np.complex64)
    val_log = np.sum(log_rms[ngh] * w_val, 1).astype(np.float32)
    return val_c, val_log, e_ph, e_sc


def _get_device(args):
    if args.device != "auto": return args.device
    try:
        import torch; return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError: return "cpu"

def _find_checkpoint(run, seed):
    pattern = f"idw_residual_k8_s{seed}"
    ckpt = run / "models" / pattern / "best.pt"
    if ckpt.exists(): return ckpt
    # Try alternative seed
    for alt_seed in [20260801, 20260731]:
        alt = run / "models" / f"idw_residual_k8_s{alt_seed}" / "best.pt"
        if alt.exists(): return alt
    raise FileNotFoundError(f"Checkpoint not found. Looked for: {ckpt}")


# ============================================================================
# Main
# ============================================================================
def main():
    args = parse_args()
    if args.run_dir is None:
        args.run_dir = args.data_dir / "v10_run"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    print(f"V10 Full Pipeline")
    print(f"  Data: {args.data_dir}")
    print(f"  Run:  {args.run_dir}")
    print(f"  Device: {_get_device(args)}")

    # Step 1: Prepare data
    print(f"\n{'='*50}\nSTEP 1: Prepare Data\n{'='*50}")
    step_prepare(args)

    # Step 2: Train v2
    print(f"\n{'='*50}\nSTEP 2: Train V2 Backbone\n{'='*50}")
    step_train_v2(args)

    # Step 3: Cache + geometry + phase + scale
    print(f"\n{'='*50}\nSTEP 3: Cache, Geometry, Phase, Scale\n{'='*50}")
    step_cache_all(args)

    # Step 4: Evaluate
    print(f"\n{'='*50}\nSTEP 4: Evaluate\n{'='*50}")
    step_evaluate(args)

    # Step 5: Generate submissions
    print(f"\n{'='*50}\nSTEP 5: Generate Submissions\n{'='*50}")
    step_submit(args)

    print(f"\n{'='*50}\nPIPELINE COMPLETE\n{'='*50}")


if __name__ == "__main__":
    main()
