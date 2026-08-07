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
    """Three-stage v2 training with 2000-pt inner holdout.

    Stage 1: 1600/400 → find best_epoch (keeps compat with existing split)
    Stage 2: 1800/200 inner holdout from all 2000 → find best_epoch_2000
    Stage 3: retrain on all 2000 for best_epoch_2000
    """
    import shutil
    from wireless_baseline.residual_pipeline import train_idw_residual

    run = args.run_dir
    ckpt_2000 = run / "models" / f"idw_residual_k8_s{args.seed}_2000pt" / "best.pt"

    if ckpt_2000.exists():
        print(f"  v2 2000-pt checkpoint exists, skipping")
        return {"checkpoint": str(ckpt_2000)}

    device = _get_device(args)

    # ---- Stage 1: 1600/400 baseline (keep for validation reference) ----
    ckpt_1600 = run / "models" / f"idw_residual_k8_s{args.seed}" / "best.pt"
    if not ckpt_1600.exists():
        print(f"  [Stage 1] Training v2 on 1600/400 ({args.epochs} epochs, {device})")
        t0 = time.time()
        r1 = train_idw_residual(
            run, k=8, device_requested=device, seed=args.seed,
            hidden_dim=48, cell_dim=32, max_logit_residual=0.75,
            epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.lr, weight_decay=1e-6,
            nmse_guard_weight=0.01, residual_regularization=1e-3,
            patience=40, print_every=10,
        )
        print(f"  Stage 1 done in {time.time()-t0:.0f}s, best_epoch={r1['best_epoch']}")
    else:
        print(f"  [Stage 1] 1600/400 model exists, skipping")

    # ---- Stage 2: 5-fold CV from 2000 (1600/400 per fold) ----
    split_path = run / "split.npz"
    split_backup = run / "split_1600_400.npz"
    if not split_backup.exists():
        shutil.copy(split_path, split_backup)

    # Backup and remove old checkpoint
    old_ckpt_dir = run / "models" / f"idw_residual_k8_s{args.seed}"
    old_ckpt = old_ckpt_dir / "best.pt"
    ckpt_backup_dir = run / "models" / f"idw_residual_k8_s{args.seed}_stage1_backup"
    if old_ckpt.exists():
        ckpt_backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(old_ckpt, ckpt_backup_dir / "best.pt")

    rng = np.random.RandomState(args.seed + 100)
    perm = rng.permutation(2000)
    fold_size = 400
    best_epochs = []

    print(f"  [Stage 2] 5-fold CV: 1600 train / 400 val per fold")
    t0 = time.time()
    for fold in range(5):
        val_start = fold * fold_size
        val_end = val_start + fold_size
        fold_val = perm[val_start:val_end].astype(np.int32)
        fold_train = np.concatenate([
            perm[:val_start], perm[val_end:]
        ]).astype(np.int32)

        np.savez(split_path,
                 original_indices=np.arange(2000, dtype=np.int64),
                 train_indices=fold_train,
                 val_indices=fold_val)

        # Remove previous checkpoint
        if old_ckpt_dir.exists():
            shutil.rmtree(old_ckpt_dir)

        r_fold = train_idw_residual(
            run, k=8, device_requested=device, seed=args.seed,
            hidden_dim=48, cell_dim=32, max_logit_residual=0.75,
            epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.lr, weight_decay=1e-6,
            nmse_guard_weight=0.01, residual_regularization=1e-3,
            patience=40, print_every=50,
        )
        be = r_fold["best_epoch"]
        best_epochs.append(be)
        print(f"    Fold {fold+1}/5: best_epoch={be}  val_score={r_fold['best_validation_full_score']:.6f}")

    best_epoch_2000 = int(np.median(best_epochs))
    elapsed = time.time() - t0
    print(f"  Stage 2 done in {elapsed:.0f}s: best_epochs={best_epochs} → median={best_epoch_2000}")

    # ---- Stage 3: retrain on ALL 2000 for best_epoch_2000 ----
    if best_epoch_2000 <= 0:
        print(f"  [Stage 3] best_epoch=0 (IDW baseline), copying any CV fold model")
        ckpt_2000.parent.mkdir(parents=True, exist_ok=True)
        ckpt_final = old_ckpt_dir / "best.pt"
        if ckpt_final.exists():
            shutil.copy(ckpt_final, ckpt_2000)
        elif ckpt_backup_dir.exists() and (ckpt_backup_dir / "best.pt").exists():
            shutil.copy(ckpt_backup_dir / "best.pt", ckpt_2000)
        shutil.copy(split_backup, split_path)
        return {"checkpoint": str(ckpt_2000), "best_epoch_2000": 0}

    # All-2000 split
    np.savez(split_path,
             original_indices=np.arange(2000, dtype=np.int64),
             train_indices=np.arange(2000, dtype=np.int32),
             val_indices=np.arange(0, 400, dtype=np.int32))  # placeholder val

    # Remove checkpoint so retraining starts fresh
    if old_ckpt_dir.exists():
        shutil.rmtree(old_ckpt_dir)

    print(f"  [Stage 3] Retraining on all 2000 for {best_epoch_2000} epochs")
    t0 = time.time()
    r3 = train_idw_residual(
        run, k=8, device_requested=device, seed=args.seed,
        hidden_dim=48, cell_dim=32, max_logit_residual=0.75,
        epochs=best_epoch_2000, batch_size=args.batch_size,
        learning_rate=args.lr, weight_decay=1e-6,
        nmse_guard_weight=0.01, residual_regularization=1e-3,
        patience=best_epoch_2000 + 10, print_every=max(10, best_epoch_2000 // 5),
    )

    # Copy final checkpoint to 2000pt location
    ckpt_final = old_ckpt_dir / "best.pt"
    ckpt_2000.parent.mkdir(parents=True, exist_ok=True)
    if ckpt_final.exists():
        shutil.copy(ckpt_final, ckpt_2000)

    # Restore original split
    shutil.copy(split_backup, split_path)

    print(f"  Stage 3 done in {time.time()-t0:.0f}s, 2000-pt model at {ckpt_2000}")
    return {"checkpoint": str(ckpt_2000), "best_epoch_2000": best_epoch_2000}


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

    # 3a: v2 cache (skip if using 2000pt model — submit step regenerates)
    ckpt = _find_checkpoint(run, args.seed)
    is_2000pt = "_2000pt" in str(ckpt)
    if is_2000pt:
        print("  [3a] Using 2000-pt model, v2 cache will be regenerated at submit time")
    elif not (run / "v2_base_targets.npy").exists():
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
    # Skip if metrics exist
    pattern = "metrics_confidence-scale-v10-pointcloud-ridge-scale.json"
    if list(run.glob(f"metrics_confidence-scale-v10-*.json")):
        existing = run.glob(pattern)
        for p in existing:
            with open(p) as f: m = json.load(f)
            print(f"  Evaluation exists: {p.name}")
            print(f"    PAS={m['C1_PAS_cosine']:.6f} PDP={m['C2_PDP_cosine']:.6f} "
                  f"NMSE={m['C3_global_NMSE']:.6f} Composite={m['composite_score']:.6f}")
            return m
        print("  Metrics exist, skipping evaluation")
        return {}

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
    """Generate 6 submission variants — refit phase & scale on ALL 2000 positions."""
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
    geo_feat = np.load(run / "pointcloud_geometry_v9.npz", allow_pickle=False)["features"]
    all_ranges = np.linalg.norm(positions - bs.reshape(1, 3), axis=1)

    # ================================================================
    # Refit phase & scale on ALL 2000 positions
    # ================================================================
    print("Refitting phase & scale on all 2000 positions...")

    # Generate v2 predictions for all 2000 via LOO
    import torch
    ckpt = _find_checkpoint(run, args.seed)
    model, selected = _load_residual_model(ckpt, device)
    k = int(selected["k"])

    # LOO neighbours for all 2000
    all_ngh_full, all_dist = nearest_training_neighbours(
        positions, np.arange(len(positions), dtype=np.int64),
        candidate_indices=np.arange(len(positions), dtype=np.int64),
        k=k, exclude_same_index=True)

    # v2 predictions for all 2000
    v2_pred_c = np.zeros((len(positions), D), dtype=np.complex64)
    v2_pred_log = np.zeros(len(positions), dtype=np.float32)
    all_ngh = all_ngh_full  # these already index into full positions array

    pair_raw = local_pair_features(positions, positions, all_ngh, bs.astype(np.float32))
    pair_feat = normalize_pair_features(pair_raw,
        np.asarray(selected["feature_mean"], dtype=np.float32),
        np.asarray(selected["feature_std"], dtype=np.float32))

    for start in range(0, len(positions), 16):
        stop = min(len(positions), start + 16)
        with torch.no_grad():
            tt, pt, _ = model(
                torch.from_numpy(np.array(targets[all_ngh[start:stop]], copy=True)).to(device),
                torch.from_numpy(np.array(pair_feat[start:stop], copy=True)).to(device),
                torch.from_numpy(np.array(all_dist[start:stop], copy=True)).to(device),
                torch.from_numpy(np.array(log_rms[all_ngh[start:stop]], copy=True)).to(device))
        v2_pred_c[start:stop] = (tt[:, :D] + 1j * tt[:, D:]).cpu().numpy().astype(np.complex64)
        v2_pred_log[start:stop] = pt.cpu().numpy().astype(np.float32)
    print(f"  v2 LOO predictions computed for all {len(positions)} positions")

    # --- Refit phase on all 2000 ---
    anc_all = all_ngh[:, 0]
    dr_all = (all_ranges - all_ranges[anc_all]).astype(np.float64)
    tc_all = targets[:, :D] + 1j * targets[:, D:]

    cross_all = np.sum(np.conj(v2_pred_c) * tc_all, 1)
    imp_all = np.abs(cross_all).astype(np.float64)
    pt_all = np.where(imp_all > 1e-30, cross_all / imp_all, 1.0 + 0j)

    cand = np.arange(-300, 0.01, 0.5, dtype=np.float64)
    bs_v, bk, bb = -float("inf"), 0.0, 1.0 + 0j
    W = imp_all * pt_all.astype(np.complex128)
    for s in range(0, len(cand), 512):
        v = cand[s:s + 512]; res = np.exp(-1j * v[:, None] * dr_all[None, :]) @ W
        sc = np.abs(res); idx = int(np.argmax(sc))
        if float(sc[idx]) > bs_v: bs_v, bk, bb = float(sc[idx]), float(v[idx]), complex(res[idx] / abs(res[idx])) if abs(res[idx]) > 1e-30 else 1.0 + 0j
    print(f"  Phase (2000-pt): k={bk:.4f} bias={bb:.4f}")

    # --- Refit scale on all 2000 ---
    v2_ph_all = v2_pred_c * np.exp(1j * bk * dr_all).astype(np.complex64)[:, None] * bb
    cs_all = np.real(np.sum(np.conj(v2_ph_all) * tc_all, 1))
    pn2_all = np.sum(np.abs(v2_ph_all) ** 2, 1)
    s_opt = np.where(pn2_all > 1e-30, cs_all / pn2_all, 0.0)
    s_target = np.clip(s_opt, 0.1, 1.2)

    basic_all = np.stack([all_ranges,
        np.linalg.norm(positions - positions[anc_all], axis=1),
        np.abs(dr_all)], 1).astype(np.float32)
    pc8_all = geo_feat[:, :8].astype(np.float32)
    feat_all = np.concatenate([basic_all, pc8_all], 1)

    X = np.asarray(feat_all, dtype=np.float64); y = np.asarray(s_target, dtype=np.float64)
    wt = np.asarray(pn2_all, dtype=np.float64)
    mu, sg = np.mean(X, 0), np.std(X, 0); sg[sg < 1e-8] = 1.0
    Xn = (X - mu) / sg; Ds = np.column_stack([np.ones(len(X)), Xn])
    ws = np.maximum(wt / max(np.mean(wt), 1e-30), 1e-12)
    G = Ds.T @ (ws[:, None] * Ds); P = np.eye(Ds.shape[1]) * 10.0; P[0, 0] = 0.0
    try: cf = np.linalg.solve(G + P, Ds.T @ (ws * y))
    except: cf = np.linalg.lstsq(G + P, Ds.T @ (ws * y), rcond=None)[0]
    scale_coef = cf[1:].astype(np.float32); scale_inter = float(cf[0])
    print(f"  Scale (2000-pt): intercept={scale_inter:.4f}")

    # Save refit models
    refit_model = {
        "radial_k": bk, "radial_bias": [bb.real, bb.imag],
        "scale_mean": mu.astype(np.float32), "scale_std": sg.astype(np.float32),
        "scale_coefficient": scale_coef, "scale_intercept": scale_inter,
        "scale_floor": 0.1, "scale_ceiling": 1.2,
    }
    np.savez(run / "v10_2000pt_model.npz",
             radial_k=bk, radial_bias=np.array([bb.real, bb.imag]),
             point_mean=mu.astype(np.float32), point_std=sg.astype(np.float32),
             point_coefficient=scale_coef, point_intercept=np.float32(scale_inter),
             scale_floor=np.float32(0.1), scale_ceiling=np.float32(1.2))

    # ================================================================
    # Now predict on test positions
    # ================================================================
    print("\nPredicting on 500 test positions...")
    test_pos = np.load(data / "Round1_Test_Pos.npy", allow_pickle=False)
    test_pos = np.asarray(test_pos[:500], dtype=np.float64)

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

    # v2 predictions for test (using ALL 2000 as reference)
    print("Computing v2 backbone predictions for test...")
    ngh_t, dist_t = nearest_external_neighbours(
        positions, test_pos, np.arange(len(positions), dtype=np.int64), k)
    pair_raw_t = local_pair_features(positions, test_pos, ngh_t, bs.astype(np.float32))
    pair_feat_t = normalize_pair_features(pair_raw_t,
        np.asarray(selected["feature_mean"], dtype=np.float32),
        np.asarray(selected["feature_std"], dtype=np.float32))

    v2_c = np.zeros((500, D), dtype=np.complex64)
    v2_l = np.zeros(500, dtype=np.float32)
    for start in range(0, 500, 16):
        stop = min(500, start + 16)
        with torch.no_grad():
            tt, pt, _ = model(
                torch.from_numpy(np.array(targets[ngh_t[start:stop]], copy=True)).to(device),
                torch.from_numpy(np.array(pair_feat_t[start:stop], copy=True)).to(device),
                torch.from_numpy(np.array(dist_t[start:stop], copy=True)).to(device),
                torch.from_numpy(np.array(log_rms[ngh_t[start:stop]], copy=True)).to(device))
        v2_c[start:stop] = (tt[:, :D] + 1j * tt[:, D:]).cpu().numpy().astype(np.complex64)
        v2_l[start:stop] = pt.cpu().numpy().astype(np.float32)

    # Common features for test (with refit 2000-pt models)
    anc_t = ngh_t[:, 0]
    dr_t = (np.linalg.norm(test_pos - bs.reshape(1, 3), axis=1) - all_ranges[anc_t]).astype(np.float64)
    basic_t = np.stack([np.linalg.norm(test_pos - bs.reshape(1, 3), axis=1),
        np.linalg.norm(test_pos - positions[anc_t], axis=1), np.abs(dr_t)], 1).astype(np.float32)
    test_feat = np.concatenate([basic_t, test_pc], 1)

    # Use refit 2000-pt phase and scale
    v10_phase = np.exp(1j * bk * dr_t) * bb
    normed = (test_feat - mu.astype(np.float32)) / np.maximum(sg.astype(np.float32), 1e-8)
    raw_s = normed @ scale_coef + scale_inter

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

    # A: v10 default (2000-pt phase + scale)
    print("\nA: v10 (2000-pt phase+scale)")
    sA = np.clip(raw_s, 0.1, 1.2).astype(np.float32)
    _save(_ch(v2_c, v10_phase, sA, v2_l), "A_v10_default_2000pt")

    # B: no scale
    print("B: no scale")
    _save(_ch(v2_c, v10_phase, np.ones(500, dtype=np.float32), v2_l), "B_no_scale_2000pt")

    # C: ceil=2.0
    print("C: relaxed ceiling")
    _save(_ch(v2_c, v10_phase, np.clip(raw_s, 0.1, 2.0).astype(np.float32), v2_l), "C_ceil2_2000pt")

    # D: no floor
    print("D: no floor")
    _save(_ch(v2_c, v10_phase, np.clip(raw_s, 0.0, 1.2).astype(np.float32), v2_l), "D_no_floor_2000pt")

    # E: pure IDW (refit on all 2000)
    print("E: pure IDW (2000-pt refit)")
    e_c, e_l, e_ph, e_sc = _make_pure_idw_2000pt(
        positions, targets, log_rms, test_pos, ngh_t, dist_t, bs, all_ranges, geo_feat, test_feat)
    _save(_ch(e_c, e_ph, e_sc, e_l), "E_pure_idw_2000pt")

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
    _save(chF, "F_ensemble_2000pt")

    print(f"\nAll 6 variants (2000-pt refit) saved to {out_dir}")
    return {"output_dir": str(out_dir)}


def _make_pure_idw_2000pt(positions, targets, log_rms, test_pos, ngh, dist, bs, all_ranges, geo_feat, test_feat):
    """Pure IDW k=8 consensus + own phase + scale — fit on ALL positions."""
    from wireless_baseline.local_neural import nearest_training_neighbours

    N = len(positions); D = 24576
    tr_ngh_f, tr_dist = nearest_training_neighbours(
        positions, np.arange(N, dtype=np.int64),
        candidate_indices=np.arange(N, dtype=np.int64),
        k=8, exclude_same_index=True)
    tr_ngh = tr_ngh_f; tt = targets

    # Training IDW
    D = 24576
    tr_c = np.empty((N, D), dtype=np.complex64)
    w_tr = 1.0 / np.maximum(tr_dist, 1e-6) ** 2; w_tr /= w_tr.sum(1, keepdims=True)
    for i in range(N):
        nc = tt[tr_ngh[i], :D] + 1j * tt[tr_ngh[i], D:]
        ph = np.ones(8, dtype=np.complex128)
        for _ in range(5):
            avg = np.sum(nc * ph[:, None], 0); avg /= max(np.linalg.norm(avg), 1e-30)
            cr = np.sum(np.conj(nc) * avg[None, :], 1); ph = cr / np.maximum(np.abs(cr), 1e-30)
        nc *= np.conj(ph)[:, None]; tr_c[i] = np.sum(nc * w_tr[i, :, None], 0).astype(np.complex64)

    # Fit phase
    ta = tr_ngh[:, 0]
    tdr = (all_ranges - all_ranges[ta]).astype(np.float64)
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
    tr_basic = np.stack([all_ranges,
        np.linalg.norm(positions - positions[ta], axis=1),
        np.abs(tdr)], 1).astype(np.float32)
    tr_pc8 = geo_feat[:, :8].astype(np.float32)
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

def _find_checkpoint(run, seed=None):
    """Find v2 checkpoint, preferring 2000-pt model."""
    models_dir = run / "models"
    if not models_dir.exists():
        return run / "models" / f"idw_residual_k8_s{seed or 20260801}_2000pt" / "best.pt"
    # Prefer 2000-pt
    for suffix in ["_2000pt", ""]:
        if seed:
            ckpt = models_dir / f"idw_residual_k8_s{seed}{suffix}" / "best.pt"
            if ckpt.exists(): return ckpt
    # Try any idw_residual checkpoint, prefer 2000pt
    for d in sorted(models_dir.glob("idw_residual_k8_*_2000pt")):
        ckpt = d / "best.pt"
        if ckpt.exists(): return ckpt
    for d in sorted(models_dir.glob("idw_residual_k8_*")):
        ckpt = d / "best.pt"
        if ckpt.exists(): return ckpt
    return models_dir / f"idw_residual_k8_s{seed or 20260801}_2000pt" / "best.pt"


# ============================================================================
# Pretrained model loader
# ============================================================================
def _load_pretrained(run: Path) -> bool:
    """Copy pretrained models into run directory. Returns True if successful."""
    pretrained = HERE / "pretrained"
    if not pretrained.exists() or not (pretrained / "v2_backbone.pt").exists():
        return False

    print("  Using pretrained models from pretrained/")
    import shutil

    # v2 backbone
    models_dir = run / "models"
    # Find which checkpoint path the pipeline expects
    # Try to detect existing seed from any idw_residual dir
    v2_dir = None
    for d in sorted(models_dir.glob("idw_residual_k8_*"), reverse=True):
        v2_dir = d
        break
    if v2_dir is None:
        v2_dir = models_dir / "idw_residual_k8_s20260801_2000pt"
    v2_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(pretrained / "v2_backbone.pt", v2_dir / "best.pt")

    # Phase targets
    shutil.copy(pretrained / "global_phase_targets_v8.npz", run / "global_phase_targets_v8.npz")

    # Pointcloud geometry
    if not (run / "pointcloud_geometry_v9.npz").exists():
        shutil.copy(pretrained / "pointcloud_geometry_v9.npz", run / "pointcloud_geometry_v9.npz")

    # Confidence scale
    if not (run / "confidence_scale_v10.npz").exists():
        shutil.copy(pretrained / "confidence_scale_v10.npz", run / "confidence_scale_v10.npz")

    print(f"  Pretrained models loaded into {run}")
    return True


# ============================================================================
# Main
# ============================================================================
def main():
    args = parse_args()
    if args.run_dir is None:
        args.run_dir = args.data_dir / "v10_run"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    # Check for pretrained models
    has_pretrained = _load_pretrained(args.run_dir)

    print(f"V10 Full Pipeline")
    print(f"  Data: {args.data_dir}")
    print(f"  Run:  {args.run_dir}")
    print(f"  Device: {_get_device(args)}")

    # Step 1: Prepare data
    print(f"\n{'='*50}\nSTEP 1: Prepare Data\n{'='*50}")
    step_prepare(args)

    if has_pretrained:
        print(f"\n{'='*50}\nSKIPPING training — using pretrained models\n{'='*50}")
    else:
        # Step 2: Train v2
        print(f"\n{'='*50}\nSTEP 2: Train V2 Backbone\n{'='*50}")
        step_train_v2(args)

        # Step 3: Cache + geometry + phase + scale
        print(f"\n{'='*50}\nSTEP 3: Cache, Geometry, Phase, Scale\n{'='*50}")
        step_cache_all(args)

        # Step 4: Evaluate
        print(f"\n{'='*50}\nSTEP 4: Evaluate\n{'='*50}")
        step_evaluate(args)

    # Step 5: Generate submissions (always runs — uses available models)
    print(f"\n{'='*50}\nSTEP 5: Generate Submissions\n{'='*50}")
    step_submit(args)

    print(f"\n{'='*50}\nPIPELINE COMPLETE\n{'='*50}")


if __name__ == "__main__":
    main()
