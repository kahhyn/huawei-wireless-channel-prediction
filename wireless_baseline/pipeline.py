from __future__ import annotations

import csv
import json
import math
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import StreamingCompetitionMetrics
from .transforms import (
    DEFAULT_DELAY_INDICES,
    channel_to_normalized_target_np,
    fit_feature_normalizer,
    normalize_features,
    normalized_target_to_channel_np,
    parse_delay_indices,
    raw_position_features,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return requested


def _required_source_paths(root: Path) -> dict[str, Path]:
    paths = {
        "setup": root / "Round1_Setup.json",
        "train_positions": root / "Round1_Train_Pos.npy",
        "train_channel": root / "Round1_Train_Channel.npy",
        "test_positions": root / "Round1_Test_Pos.npy",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing required files: {missing}")
    return paths


def prepare_cache(
    root: Path,
    work_dir: Path,
    *,
    seed: int,
    val_size: int,
    max_samples: int,
    delay_indices: np.ndarray,
) -> dict[str, Any]:
    root = root.resolve()
    work_dir = work_dir.resolve()
    manifest_path = work_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(
            f"{manifest_path} already exists; use a new work directory to preserve provenance"
        )
    work_dir.mkdir(parents=True, exist_ok=True)
    source = _required_source_paths(root)
    setup = load_json(source["setup"])
    positions_all = np.load(source["train_positions"], mmap_mode="r", allow_pickle=False)
    channel = np.load(source["train_channel"], mmap_mode="r", allow_pickle=False)
    if positions_all.shape != (2000, 3):
        raise ValueError(f"expected train positions (2000, 3), got {positions_all.shape}")
    if channel.shape != (2000, 256, 4, 192) or channel.dtype != np.complex64:
        raise ValueError(f"unexpected training channel: {channel.shape}, {channel.dtype}")

    rng = np.random.default_rng(seed)
    if max_samples > 0:
        if max_samples > len(positions_all):
            raise ValueError("max_samples exceeds available samples")
        original_indices = np.sort(
            rng.choice(len(positions_all), size=max_samples, replace=False)
        )
    else:
        original_indices = np.arange(len(positions_all), dtype=np.int64)
    num_samples = len(original_indices)
    if not 1 <= val_size < num_samples:
        raise ValueError(f"val_size must be in [1, {num_samples - 1}]")

    local_perm = rng.permutation(num_samples)
    val_indices = np.sort(local_perm[:val_size])
    train_indices = np.sort(local_perm[val_size:])
    if np.intersect1d(train_indices, val_indices).size:
        raise RuntimeError("train/validation overlap detected")

    positions = np.asarray(positions_all[original_indices], dtype=np.float64)
    np.save(work_dir / "positions.npy", positions)
    np.savez(
        work_dir / "split.npz",
        original_indices=original_indices,
        train_indices=train_indices,
        val_indices=val_indices,
    )

    complex_size = 2 * 8 * 16 * 4 * len(delay_indices)
    real_size = 2 * complex_size
    targets = np.lib.format.open_memmap(
        work_dir / "targets.npy",
        mode="w+",
        dtype=np.float32,
        shape=(num_samples, real_size),
    )
    log_rms = np.lib.format.open_memmap(
        work_dir / "log10_rms.npy",
        mode="w+",
        dtype=np.float32,
        shape=(num_samples,),
    )
    retained = np.empty(num_samples, dtype=np.float64)
    zero_count = 0
    started = time.time()
    for local_idx, original_idx in enumerate(original_indices):
        raw = np.asarray(channel[int(original_idx)])
        target, power, fraction = channel_to_normalized_target_np(raw, delay_indices)
        targets[local_idx] = target
        log_rms[local_idx] = power
        retained[local_idx] = fraction
        zero_count += int(not np.any(raw))
        if (local_idx + 1) % 100 == 0 or local_idx + 1 == num_samples:
            print(
                f"prepare {local_idx + 1}/{num_samples} "
                f"elapsed={time.time() - started:.1f}s",
                flush=True,
            )
    targets.flush()
    log_rms.flush()

    manifest = {
        "schema_version": 1,
        "created_at": utc_now(),
        "status": "prepared",
        "project_root": str(root),
        "work_dir": str(work_dir),
        "seed": seed,
        "num_samples": num_samples,
        "num_train": int(len(train_indices)),
        "num_validation": int(len(val_indices)),
        "source_num_train": int(channel.shape[0]),
        "delay_indices": delay_indices.tolist(),
        "target_real_dimension": real_size,
        "array_layout": "m = polarization*128 + horizontal*8 + vertical",
        "channel_shape": list(channel.shape),
        "channel_dtype": str(channel.dtype),
        "zero_channel_count_selected": zero_count,
        "retained_energy": {
            "mean": float(retained.mean()),
            "q10": float(np.quantile(retained, 0.1)),
            "median": float(np.median(retained)),
            "q90": float(np.quantile(retained, 0.9)),
        },
        "setup_P_Train_ignored": setup.get("P_Train"),
        "effective_P_Train": int(channel.shape[0]),
        "bs_position": setup["X"],
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    save_json(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def fit_pca(
    work_dir: Path,
    *,
    rank: int,
    device_requested: str,
    seed: int,
    niter: int,
    oversample: int,
    transform_batch_size: int,
) -> dict[str, Any]:
    import torch

    work_dir = work_dir.resolve()
    pca_path = work_dir / "pca.npz"
    if pca_path.exists():
        raise FileExistsError(f"{pca_path} already exists; refusing to overwrite")
    manifest = load_json(work_dir / "manifest.json")
    split = np.load(work_dir / "split.npz")
    train_indices = split["train_indices"]
    targets = np.load(work_dir / "targets.npy", mmap_mode="r", allow_pickle=False)
    log_rms = np.load(work_dir / "log10_rms.npy", mmap_mode="r", allow_pickle=False)
    if not 1 <= rank < min(len(train_indices), targets.shape[1]):
        raise ValueError("PCA rank is outside the valid range")

    device = resolve_device(device_requested)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(
        f"loading PCA matrix train={len(train_indices)} dim={targets.shape[1]} "
        f"device={device}",
        flush=True,
    )
    x_np = np.asarray(targets[train_indices], dtype=np.float32)
    x = torch.from_numpy(x_np).to(device)
    mean = x.mean(dim=0)
    centered = x - mean
    q = min(rank + oversample, min(centered.shape))
    started = time.time()
    _, singular_values, v = torch.pca_lowrank(
        centered, q=q, center=False, niter=niter
    )
    components = v[:, :rank].T.contiguous()
    singular_values = singular_values[:rank]
    total_variance_energy = torch.sum(centered * centered).item()
    explained_ratio = float(
        torch.sum(singular_values * singular_values).item()
        / max(total_variance_energy, 1e-30)
    )
    print(f"PCA fit elapsed={time.time() - started:.1f}s", flush=True)

    del centered, x
    if device == "cuda":
        torch.cuda.empty_cache()
    mean_np = mean.detach().cpu().numpy().astype(np.float32)
    components_np = components.detach().cpu().numpy().astype(np.float32)
    singular_np = singular_values.detach().cpu().numpy().astype(np.float32)
    del mean, singular_values, v

    latents = np.lib.format.open_memmap(
        work_dir / "latents.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(targets), rank),
    )
    mean_t = torch.from_numpy(mean_np).to(device)
    components_t = torch.from_numpy(components_np).to(device)
    for start in range(0, len(targets), transform_batch_size):
        stop = min(len(targets), start + transform_batch_size)
        batch = torch.from_numpy(np.array(targets[start:stop], copy=True)).to(device)
        z = (batch - mean_t) @ components_t.T
        latents[start:stop] = z.detach().cpu().numpy().astype(np.float32)
        print(f"PCA transform {stop}/{len(targets)}", flush=True)
    latents.flush()

    z_train = np.asarray(latents[train_indices], dtype=np.float32)
    latent_mean = z_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    latent_std = z_train.std(axis=0, dtype=np.float64).astype(np.float32)
    latent_std[latent_std < 1e-7] = 1.0
    power_train = np.asarray(log_rms[train_indices], dtype=np.float32)
    power_mean = np.float32(power_train.mean(dtype=np.float64))
    power_std = np.float32(power_train.std(dtype=np.float64))
    if power_std < 1e-7:
        power_std = np.float32(1.0)

    np.savez(
        pca_path,
        mean=mean_np,
        components=components_np,
        singular_values=singular_np,
        latent_mean=latent_mean,
        latent_std=latent_std,
        log10_rms_mean=power_mean,
        log10_rms_std=power_std,
    )
    result = {
        "completed_at": utc_now(),
        "rank": rank,
        "oversample": oversample,
        "niter": niter,
        "device": device,
        "explained_training_energy_ratio": explained_ratio,
        "train_samples": int(len(train_indices)),
        "target_dimension": int(targets.shape[1]),
        "pca_file": str(pca_path),
        "latents_file": str(work_dir / "latents.npy"),
    }
    save_json(work_dir / "pca_fit.json", result)
    manifest["status"] = "pca_fitted"
    manifest["pca"] = result
    save_json(work_dir / "manifest.json", manifest)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _load_pca(work_dir: Path) -> dict[str, np.ndarray]:
    data = np.load(work_dir / "pca.npz")
    return {name: data[name] for name in data.files}


def _make_features(
    positions: np.ndarray,
    bs_position: np.ndarray,
    train_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = raw_position_features(positions, bs_position)
    mean, std = fit_feature_normalizer(raw[train_indices])
    return normalize_features(raw, mean, std), mean, std


def train_regressor(
    work_dir: Path,
    *,
    model_kind: str,
    device_requested: str,
    seed: int,
    hidden_dim: int,
    hidden_layers: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    power_loss_weight: float,
    patience: int,
    print_every: int,
) -> dict[str, Any]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from .models import build_model

    work_dir = work_dir.resolve()
    model_dir = work_dir / "models" / model_kind
    checkpoint_path = model_dir / "best.pt"
    if checkpoint_path.exists():
        raise FileExistsError(f"{checkpoint_path} already exists; refusing to overwrite")
    model_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_json(work_dir / "manifest.json")
    split = np.load(work_dir / "split.npz")
    train_indices = split["train_indices"]
    val_indices = split["val_indices"]
    positions = np.load(work_dir / "positions.npy", allow_pickle=False)
    latents = np.load(work_dir / "latents.npy", allow_pickle=False)
    log_rms = np.load(work_dir / "log10_rms.npy", allow_pickle=False)
    pca = _load_pca(work_dir)
    rank = latents.shape[1]
    features, feature_mean, feature_std = _make_features(
        positions, np.asarray(manifest["bs_position"]), train_indices
    )
    z_standard = (latents - pca["latent_mean"]) / pca["latent_std"]
    power_standard = (log_rms - pca["log10_rms_mean"]) / pca["log10_rms_std"]
    targets = np.concatenate([z_standard, power_standard[:, None]], axis=1).astype(
        np.float32
    )

    device = resolve_device(device_requested)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = build_model(
        model_kind,
        input_dim=features.shape[1],
        output_dim=rank + 1,
        hidden_dim=hidden_dim,
        hidden_layers=hidden_layers,
    ).to(device)
    parameter_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(10, patience // 4), min_lr=1e-6
    )

    def dataset(indices: np.ndarray) -> TensorDataset:
        return TensorDataset(
            torch.from_numpy(features[indices]), torch.from_numpy(targets[indices])
        )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        dataset(train_indices),
        batch_size=min(batch_size, len(train_indices)),
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    val_loader = DataLoader(
        dataset(val_indices),
        batch_size=min(batch_size * 2, len(val_indices)),
        shuffle=False,
        num_workers=0,
    )

    def run_epoch(loader: DataLoader, training: bool) -> tuple[float, float, float]:
        model.train(training)
        total_loss = latent_total = power_total = 0.0
        count = 0
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            with torch.set_grad_enabled(training):
                pred = model(x_batch)
                latent_loss = nn.functional.mse_loss(pred[:, :rank], y_batch[:, :rank])
                power_loss = nn.functional.mse_loss(pred[:, rank], y_batch[:, rank])
                loss = latent_loss + power_loss_weight * power_loss
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
            n = len(x_batch)
            total_loss += float(loss.item()) * n
            latent_total += float(latent_loss.item()) * n
            power_total += float(power_loss.item()) * n
            count += n
        return total_loss / count, latent_total / count, power_total / count

    history: list[dict[str, float | int]] = []
    best_val = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    started = time.time()
    for epoch in range(1, epochs + 1):
        train_loss, train_latent, train_power = run_epoch(train_loader, True)
        val_loss, val_latent, val_power = run_epoch(val_loader, False)
        scheduler.step(val_loss)
        lr = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_latent_mse": train_latent,
            "train_log_power_mse": train_power,
            "val_loss": val_loss,
            "val_latent_mse": val_latent,
            "val_log_power_mse": val_power,
            "learning_rate": lr,
        }
        history.append(row)
        if val_loss < best_val - 1e-7:
            best_val = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_kind": model_kind,
                    "input_dim": features.shape[1],
                    "output_dim": rank + 1,
                    "hidden_dim": hidden_dim,
                    "hidden_layers": hidden_layers,
                    "feature_mean": feature_mean,
                    "feature_std": feature_std,
                    "bs_position": np.asarray(manifest["bs_position"], dtype=np.float32),
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val,
                    "power_loss_weight": power_loss_weight,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
        if epoch == 1 or epoch % print_every == 0:
            print(
                f"epoch={epoch} train={train_loss:.6f} val={val_loss:.6f} "
                f"latent={val_latent:.6f} power={val_power:.6f} lr={lr:.2e}",
                flush=True,
            )
        if epochs_without_improvement >= patience:
            print(f"early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
            break

    history_path = model_dir / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    # Reopen the selected checkpoint and verify that it is usable.
    selected = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(selected["model_state"])
    reloaded_val, _, _ = run_epoch(val_loader, False)
    if not math.isfinite(reloaded_val):
        raise RuntimeError("reloaded checkpoint produced a non-finite validation loss")

    result = {
        "completed_at": utc_now(),
        "model_kind": model_kind,
        "device": device,
        "seed": seed,
        "parameter_count": parameter_count,
        "hidden_dim": hidden_dim,
        "hidden_layers": hidden_layers,
        "max_epochs": epochs,
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "reloaded_val_loss": reloaded_val,
        "training_seconds": time.time() - started,
        "checkpoint": str(checkpoint_path),
        "history": str(history_path),
    }
    save_json(model_dir / "train_result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _predict_model_outputs(
    work_dir: Path,
    checkpoint_path: Path,
    positions: np.ndarray,
    device_requested: str,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    from .models import build_model

    pca = _load_pca(work_dir)
    device = resolve_device(device_requested)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(
        checkpoint["model_kind"],
        checkpoint["input_dim"],
        checkpoint["output_dim"],
        checkpoint["hidden_dim"],
        checkpoint["hidden_layers"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    raw = raw_position_features(positions, checkpoint["bs_position"])
    features = normalize_features(
        raw,
        np.asarray(checkpoint["feature_mean"]),
        np.asarray(checkpoint["feature_std"]),
    )
    with torch.no_grad():
        output = model(torch.from_numpy(features).to(device)).cpu().numpy()
    rank = output.shape[1] - 1
    latent = output[:, :rank] * pca["latent_std"] + pca["latent_mean"]
    log_rms = output[:, rank] * pca["log10_rms_std"] + pca["log10_rms_mean"]
    return latent.astype(np.float32), log_rms.astype(np.float32)


def evaluate_method(
    work_dir: Path,
    *,
    method: str,
    device_requested: str,
    checkpoint: Path | None,
    limit: int,
) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    manifest = load_json(work_dir / "manifest.json")
    root = Path(manifest["project_root"])
    source = _required_source_paths(root)
    channels = np.load(source["train_channel"], mmap_mode="r", allow_pickle=False)
    positions = np.load(work_dir / "positions.npy", allow_pickle=False)
    split = np.load(work_dir / "split.npz")
    original_indices = split["original_indices"]
    train_indices = split["train_indices"]
    val_indices = split["val_indices"]
    if limit > 0:
        val_indices = val_indices[:limit]
    delay_indices = np.asarray(manifest["delay_indices"], dtype=np.int64)
    targets = np.load(work_dir / "targets.npy", mmap_mode="r", allow_pickle=False)
    log_rms = np.load(work_dir / "log10_rms.npy", mmap_mode="r", allow_pickle=False)
    pca = _load_pca(work_dir) if method in {"pca-oracle", "model"} else None
    latents = (
        np.load(work_dir / "latents.npy", mmap_mode="r", allow_pickle=False)
        if method == "pca-oracle"
        else None
    )

    predicted_latent = predicted_power = None
    if method == "model":
        if checkpoint is None:
            raise ValueError("model evaluation requires --checkpoint")
        predicted_latent, predicted_power = _predict_model_outputs(
            work_dir, checkpoint.resolve(), positions[val_indices], device_requested
        )

    nearest_train = None
    if method == "knn":
        train_xy = positions[train_indices, :2]
        val_xy = positions[val_indices, :2]
        distance2 = np.sum((val_xy[:, None, :] - train_xy[None, :, :]) ** 2, axis=2)
        nearest_train = train_indices[np.argmin(distance2, axis=1)]

    metrics = StreamingCompetitionMetrics()
    started = time.time()
    for order, local_idx in enumerate(val_indices):
        true_channel = np.asarray(channels[int(original_indices[local_idx])])
        if method == "knn":
            neighbour_local = int(nearest_train[order])
            prediction = np.asarray(channels[int(original_indices[neighbour_local])])
        elif method == "crop-oracle":
            prediction = normalized_target_to_channel_np(
                np.asarray(targets[local_idx]), log_rms[local_idx], delay_indices
            )
        elif method == "pca-oracle":
            reconstructed = (
                np.asarray(latents[local_idx]) @ pca["components"] + pca["mean"]
            )
            prediction = normalized_target_to_channel_np(
                reconstructed, log_rms[local_idx], delay_indices
            )
        elif method == "model":
            reconstructed = predicted_latent[order] @ pca["components"] + pca["mean"]
            prediction = normalized_target_to_channel_np(
                reconstructed, predicted_power[order], delay_indices
            )
        else:
            raise ValueError(f"unknown evaluation method: {method}")
        metrics.update(true_channel, prediction)
        if (order + 1) % 25 == 0 or order + 1 == len(val_indices):
            print(
                f"evaluate {method} {order + 1}/{len(val_indices)} "
                f"elapsed={time.time() - started:.1f}s",
                flush=True,
            )

    result = metrics.compute()
    result.update(
        {
            "method": method,
            "completed_at": utc_now(),
            "validation_indices_count": int(len(val_indices)),
            "checkpoint": str(checkpoint.resolve()) if checkpoint else None,
            "elapsed_seconds": time.time() - started,
            "evidence_level": "exploratory_single_split",
        }
    )
    output_name = f"metrics_{method}.json"
    if method == "model" and checkpoint is not None:
        output_name = f"metrics_model_{checkpoint.parent.name}.json"
    output = work_dir / output_name
    if output.exists():
        raise FileExistsError(f"{output} already exists; refusing to overwrite")
    save_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def generate_test_channels(
    work_dir: Path,
    *,
    checkpoint: Path,
    output: Path,
    device_requested: str,
    reconstruction_batch_size: int,
    limit: int,
) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    manifest = load_json(work_dir / "manifest.json")
    root = Path(manifest["project_root"])
    source = _required_source_paths(root)
    test_positions = np.load(source["test_positions"], allow_pickle=False)
    if test_positions.shape != (500, 3):
        raise ValueError(f"unexpected test positions: {test_positions.shape}")
    if limit > 0:
        test_positions = test_positions[:limit]
    pca = _load_pca(work_dir)
    delay_indices = np.asarray(manifest["delay_indices"], dtype=np.int64)
    latent, log_rms = _predict_model_outputs(
        work_dir, checkpoint.resolve(), test_positions, device_requested
    )
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"{output} already exists; refusing to overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)
    result_array = np.lib.format.open_memmap(
        output,
        mode="w+",
        dtype=np.complex64,
        shape=(len(test_positions), 256, 4, 192),
    )
    started = time.time()
    for start in range(0, len(test_positions), reconstruction_batch_size):
        stop = min(len(test_positions), start + reconstruction_batch_size)
        reconstructed = latent[start:stop] @ pca["components"] + pca["mean"]
        result_array[start:stop] = normalized_target_to_channel_np(
            reconstructed, log_rms[start:stop], delay_indices
        )
        print(f"generate {stop}/{len(test_positions)}", flush=True)
    result_array.flush()
    del result_array
    reopened = np.load(output, mmap_mode="r", allow_pickle=False)
    expected_shape = (len(test_positions), 256, 4, 192)
    if reopened.shape != expected_shape or reopened.dtype != np.complex64:
        raise RuntimeError("generated output failed shape/dtype verification")
    if not np.isfinite(reopened[:2].real).all() or not np.isfinite(reopened[:2].imag).all():
        raise RuntimeError("generated output contains non-finite values in verification sample")
    result = {
        "completed_at": utc_now(),
        "checkpoint": str(checkpoint.resolve()),
        "output": str(output),
        "shape": list(reopened.shape),
        "dtype": str(reopened.dtype),
        "bytes": output.stat().st_size,
        "elapsed_seconds": time.time() - started,
        "warning": (
            "Smoke-test partial output; not submittable."
            if limit > 0
            else "Exploratory split-trained model; do not submit before all-data refit."
        ),
    }
    save_json(output.with_suffix(".json"), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def summarize_work_dir(work_dir: Path) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    manifest = load_json(work_dir / "manifest.json")
    summary: dict[str, Any] = {
        "work_dir": str(work_dir),
        "data": {
            "num_samples": manifest["num_samples"],
            "num_train": manifest["num_train"],
            "num_validation": manifest["num_validation"],
            "delay_indices": manifest["delay_indices"],
            "retained_energy": manifest["retained_energy"],
        },
    }
    pca_fit_path = work_dir / "pca_fit.json"
    if pca_fit_path.exists():
        pca = load_json(pca_fit_path)
        summary["pca"] = {
            "rank": pca["rank"],
            "explained_training_energy_ratio": pca[
                "explained_training_energy_ratio"
            ],
            "device": pca["device"],
        }
    residual_basis_path = work_dir / "residual_basis_fit.json"
    if residual_basis_path.exists():
        residual_basis = load_json(residual_basis_path)
        summary["residual_basis"] = {
            "rank": residual_basis["rank"],
            "explained_training_residual_energy_ratio": residual_basis[
                "explained_training_residual_energy_ratio"
            ],
            "basis_fit_scope": residual_basis["basis_fit_scope"],
            "residual_row_rms": residual_basis["residual_row_rms"],
            "device": residual_basis["device"],
        }
    shape_basis_path = work_dir / "shape_residual_basis_fit.json"
    if shape_basis_path.exists():
        shape_basis = load_json(shape_basis_path)
        summary["shape_residual_basis"] = {
            "rank": shape_basis["rank"],
            "explained_training_shape_residual_energy_ratio": shape_basis[
                "explained_training_shape_residual_energy_ratio"
            ],
            "basis_fit_scope": shape_basis["basis_fit_scope"],
            "shape_residual_row_rms": shape_basis["shape_residual_row_rms"],
            "power_residual": shape_basis["power_residual"],
            "calibration": shape_basis["calibration"],
            "device": shape_basis["device"],
        }
    metrics: dict[str, Any] = {}
    for path in sorted(work_dir.glob("metrics_*.json")):
        value = load_json(path)
        metrics[path.stem] = {
            "C1_PAS_cosine": value["C1_PAS_cosine"],
            "C2_PDP_cosine": value["C2_PDP_cosine"],
            "C3_global_NMSE": value["C3_global_NMSE"],
            "composite_score": value["composite_score"],
            "position_NMSE_median": value["position_NMSE_median"],
            "position_NMSE_q90": value.get("position_NMSE_q90"),
            "num_positions": value["num_positions"],
        }
    summary["metrics"] = metrics
    models: dict[str, Any] = {}
    model_root = work_dir / "models"
    if model_root.exists():
        for path in sorted(model_root.glob("*/train_result.json")):
            value = load_json(path)
            models[path.parent.name] = {
                "parameter_count": value["parameter_count"],
                "epochs_ran": value["epochs_ran"],
                "best_epoch": value["best_epoch"],
                "best_val_loss": value["best_val_loss"],
                "reloaded_val_loss": value["reloaded_val_loss"],
                "training_seconds": value["training_seconds"],
            }
    summary["models"] = models
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
