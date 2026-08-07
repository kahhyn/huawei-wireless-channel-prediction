from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from .local_neural import (
    fit_pair_normalizer,
    inverse_distance_weights_torch,
    normalize_pair_features,
)
from .local_pipeline import _make_graph_features, _training_arrays
from .metrics import StreamingCompetitionMetrics
from .pipeline import _required_source_paths, resolve_device, save_json, utc_now
from .residual_pipeline import _load_residual_model
from .transforms import (
    complex_to_real_vector,
    normalized_target_to_channel_np,
    real_vector_to_complex_crop,
)


SHAPE_BASIS_FILENAME = "shape_residual_basis.npz"
SHAPE_BASIS_FIT_FILENAME = "shape_residual_basis_fit.json"
BASE_TARGET_FILENAME = "v2_base_targets.npy"
BASE_POWER_FILENAME = "v2_base_log10_rms.npy"
SHAPE_RESIDUAL_FILENAME = "v2_train_shape_residuals.npy"
SHAPE_LATENT_FILENAME = "v2_train_shape_residual_latents.npy"
POWER_RESIDUAL_FILENAME = "v2_train_power_residuals.npy"
CALIBRATION_FILENAME = "robust_residual_map_calibration.json"


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _load_basis(work_dir: Path) -> dict[str, np.ndarray]:
    data = np.load(work_dir / SHAPE_BASIS_FILENAME)
    return {name: data[name] for name in data.files}


def _inverse_distance_weights_np(distances: np.ndarray) -> np.ndarray:
    inverse_square = np.reciprocal(np.maximum(distances, 1e-3) ** 2)
    return (inverse_square / np.sum(inverse_square, axis=1, keepdims=True)).astype(
        np.float32
    )


def _fit_scalar_shrinkage(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    maximum: float = 1.5,
) -> float:
    prediction64 = np.asarray(prediction, dtype=np.float64)
    target64 = np.asarray(target, dtype=np.float64)
    denominator = float(np.sum(prediction64 * prediction64))
    if denominator <= 1e-30:
        return 0.0
    value = float(np.sum(prediction64 * target64) / denominator)
    return float(np.clip(value, 0.0, maximum))


def _compose_magnitude_phase_target(
    magnitude_source: np.ndarray,
    phase_source: np.ndarray,
    num_delays: int,
) -> np.ndarray:
    """Combine angle-delay magnitudes and phases from two real-vector targets."""
    magnitude_crop = real_vector_to_complex_crop(magnitude_source, num_delays)
    phase_crop = real_vector_to_complex_crop(phase_source, num_delays)
    phase_abs = np.abs(phase_crop)
    unit_phase = np.ones_like(phase_crop, dtype=np.complex64)
    nonzero = phase_abs > 1e-12
    unit_phase[nonzero] = phase_crop[nonzero] / phase_abs[nonzero]
    combined = np.abs(magnitude_crop).astype(np.float32) * unit_phase
    return complex_to_real_vector(combined)


def _verify_backbone(
    selected: dict[str, Any],
    *,
    k: int,
    delay_indices: np.ndarray,
    bs_position: np.ndarray,
) -> None:
    if selected.get("model_kind") != "idw_residual_attention_v2":
        raise ValueError("backbone is not an IDW-residual v2 checkpoint")
    if int(selected["k"]) != k:
        raise ValueError("requested k differs from frozen v2 checkpoint")
    if not np.array_equal(np.asarray(selected["delay_indices"]), delay_indices):
        raise ValueError("delay indices differ from frozen v2 checkpoint")
    if not np.allclose(np.asarray(selected["bs_position"]), bs_position):
        raise ValueError("BS position differs from frozen v2 checkpoint")


def fit_robust_residual_map(
    work_dir: Path,
    *,
    backbone_checkpoint: Path,
    k: int,
    rank: int,
    device_requested: str,
    seed: int,
    niter: int,
    oversample: int,
    batch_size: int,
    power_clip: float,
    outage_threshold: float,
    outage_probability_threshold: float,
    permutation_seed: int,
) -> dict[str, Any]:
    import torch

    work_dir = work_dir.resolve()
    backbone_checkpoint = backbone_checkpoint.resolve()
    outputs = [
        SHAPE_BASIS_FILENAME,
        SHAPE_BASIS_FIT_FILENAME,
        BASE_TARGET_FILENAME,
        BASE_POWER_FILENAME,
        SHAPE_RESIDUAL_FILENAME,
        SHAPE_LATENT_FILENAME,
        POWER_RESIDUAL_FILENAME,
        CALIBRATION_FILENAME,
    ]
    existing = [name for name in outputs if (work_dir / name).exists()]
    if existing:
        raise FileExistsError(f"robust residual-map artifacts already exist: {existing}")

    manifest, split, positions, targets, log_rms, delay_indices = _training_arrays(
        work_dir
    )
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    if np.intersect1d(train_indices, val_indices).size:
        raise RuntimeError("training and validation position indices overlap")
    if not 1 <= rank < min(len(train_indices), targets.shape[1]):
        raise ValueError("shape PCA rank is outside the valid range")
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    device = resolve_device(device_requested)
    model, selected = _load_residual_model(backbone_checkpoint, device)
    _verify_backbone(
        selected,
        k=k,
        delay_indices=delay_indices,
        bs_position=bs_position,
    )

    train_neighbours, train_distances, train_feature_raw = _make_graph_features(
        positions,
        train_indices,
        train_indices,
        k,
        bs_position,
        exclude_same_index=True,
    )
    val_neighbours, val_distances, val_feature_raw = _make_graph_features(
        positions,
        val_indices,
        train_indices,
        k,
        bs_position,
        exclude_same_index=False,
    )
    recomputed_mean, recomputed_std = fit_pair_normalizer(train_feature_raw)
    if not np.allclose(
        recomputed_mean, np.asarray(selected["feature_mean"]), atol=1e-6
    ) or not np.allclose(
        recomputed_std, np.asarray(selected["feature_std"]), atol=1e-6
    ):
        raise ValueError("pair-feature normalizer differs from frozen v2")
    train_features = normalize_pair_features(
        train_feature_raw,
        np.asarray(selected["feature_mean"]),
        np.asarray(selected["feature_std"]),
    )
    val_features = normalize_pair_features(
        val_feature_raw,
        np.asarray(selected["feature_mean"]),
        np.asarray(selected["feature_std"]),
    )
    del train_feature_raw, val_feature_raw

    base_targets = np.lib.format.open_memmap(
        work_dir / BASE_TARGET_FILENAME,
        mode="w+",
        dtype=np.float32,
        shape=targets.shape,
    )
    base_power = np.lib.format.open_memmap(
        work_dir / BASE_POWER_FILENAME,
        mode="w+",
        dtype=np.float32,
        shape=(len(targets),),
    )

    def predict_split(
        query_indices: np.ndarray,
        neighbours: np.ndarray,
        distances: np.ndarray,
        features: np.ndarray,
        split_name: str,
    ) -> None:
        started = time.time()
        for start in range(0, len(query_indices), batch_size):
            stop = min(len(query_indices), start + batch_size)
            neighbour = neighbours[start:stop]
            with torch.no_grad():
                prediction_target_t, prediction_power_t, _ = model(
                    torch.from_numpy(np.array(targets[neighbour], copy=True)).to(
                        device
                    ),
                    torch.from_numpy(np.array(features[start:stop], copy=True)).to(
                        device
                    ),
                    torch.from_numpy(np.array(distances[start:stop], copy=True)).to(
                        device
                    ),
                    torch.from_numpy(np.array(log_rms[neighbour], copy=True)).to(
                        device
                    ),
                )
            query = query_indices[start:stop]
            base_targets[query] = prediction_target_t.cpu().numpy().astype(np.float32)
            base_power[query] = prediction_power_t.cpu().numpy().astype(np.float32)
            if stop % max(batch_size * 20, batch_size) == 0 or stop == len(query_indices):
                print(
                    f"v2 {split_name} predictions {stop}/{len(query_indices)} "
                    f"elapsed={time.time() - started:.1f}s",
                    flush=True,
                )

    predict_split(
        train_indices,
        train_neighbours,
        train_distances,
        train_features,
        "leave-one-out train",
    )
    predict_split(
        val_indices,
        val_neighbours,
        val_distances,
        val_features,
        "validation",
    )
    base_targets.flush()
    base_power.flush()

    shape_residuals = np.lib.format.open_memmap(
        work_dir / SHAPE_RESIDUAL_FILENAME,
        mode="w+",
        dtype=np.float32,
        shape=(len(train_indices), targets.shape[1]),
    )
    shape_row_rms = np.empty(len(train_indices), dtype=np.float64)
    for start in range(0, len(train_indices), batch_size):
        stop = min(len(train_indices), start + batch_size)
        query = train_indices[start:stop]
        residual = np.asarray(targets[query], dtype=np.float32) - np.asarray(
            base_targets[query], dtype=np.float32
        )
        if not np.isfinite(residual).all():
            raise RuntimeError("non-finite normalized shape residual")
        shape_residuals[start:stop] = residual
        shape_row_rms[start:stop] = np.sqrt(
            np.mean(residual.astype(np.float64) ** 2, axis=1)
        )
    shape_residuals.flush()
    power_residuals = np.asarray(log_rms[train_indices], dtype=np.float32) - np.asarray(
        base_power[train_indices], dtype=np.float32
    )
    np.save(work_dir / POWER_RESIDUAL_FILENAME, power_residuals)

    _seed_everything(seed)
    print(
        f"loading shape PCA matrix train={len(train_indices)} "
        f"dim={targets.shape[1]} rank={rank} device={device}",
        flush=True,
    )
    x = torch.from_numpy(np.asarray(shape_residuals, dtype=np.float32)).to(device)
    mean = x.mean(dim=0)
    centered = x - mean
    q = min(rank + oversample, min(centered.shape))
    pca_started = time.time()
    _, singular_values, v = torch.pca_lowrank(
        centered, q=q, center=False, niter=niter
    )
    components = v[:, :rank].T.contiguous()
    singular_values = singular_values[:rank]
    total_energy = torch.sum(centered * centered).item()
    explained_ratio = float(
        torch.sum(singular_values * singular_values).item()
        / max(total_energy, 1e-30)
    )
    print(f"shape PCA fit elapsed={time.time() - pca_started:.1f}s", flush=True)
    mean_np = mean.detach().cpu().numpy().astype(np.float32)
    components_np = components.detach().cpu().numpy().astype(np.float32)
    singular_np = singular_values.detach().cpu().numpy().astype(np.float32)
    del centered, x, mean, components, singular_values, v
    if device == "cuda":
        torch.cuda.empty_cache()

    shape_latents = np.lib.format.open_memmap(
        work_dir / SHAPE_LATENT_FILENAME,
        mode="w+",
        dtype=np.float32,
        shape=(len(train_indices), rank),
    )
    mean_t = torch.from_numpy(mean_np).to(device)
    components_t = torch.from_numpy(components_np).to(device)
    for start in range(0, len(train_indices), batch_size):
        stop = min(len(train_indices), start + batch_size)
        batch = torch.from_numpy(np.array(shape_residuals[start:stop], copy=True)).to(
            device
        )
        latent = (batch - mean_t) @ components_t.T
        shape_latents[start:stop] = latent.detach().cpu().numpy().astype(np.float32)
    shape_latents.flush()
    latent_array = np.asarray(shape_latents, dtype=np.float32)
    latent_mean = latent_array.mean(axis=0, dtype=np.float64).astype(np.float32)
    latent_std = latent_array.std(axis=0, dtype=np.float64).astype(np.float32)
    latent_std[latent_std < 1e-7] = 1.0
    np.savez(
        work_dir / SHAPE_BASIS_FILENAME,
        mean=mean_np,
        components=components_np,
        singular_values=singular_np,
        latent_mean=latent_mean,
        latent_std=latent_std,
    )

    train_row_lookup = np.full(len(positions), -1, dtype=np.int64)
    train_row_lookup[train_indices] = np.arange(len(train_indices), dtype=np.int64)
    neighbour_rows = train_row_lookup[train_neighbours]
    if np.any(neighbour_rows < 0):
        raise RuntimeError("training neighbour is outside training split")
    weights = _inverse_distance_weights_np(train_distances)
    rng = np.random.default_rng(permutation_seed)
    permutations = {
        "true": np.arange(len(train_indices), dtype=np.int64),
        "shuffled": rng.permutation(len(train_indices)),
    }
    outage_labels = (
        np.asarray(log_rms[train_indices], dtype=np.float32) <= outage_threshold
    ).astype(np.float32)
    calibration_modes: dict[str, Any] = {}
    for mode, permutation in permutations.items():
        assigned_latents = latent_array[permutation]
        predicted_latents = np.sum(
            weights[:, :, None] * assigned_latents[neighbour_rows], axis=1
        ).astype(np.float32)
        shape_numerator = 0.0
        shape_denominator = 0.0
        for start in range(0, len(train_indices), batch_size):
            stop = min(len(train_indices), start + batch_size)
            decoded = mean_np + predicted_latents[start:stop] @ components_np
            target_residual = np.asarray(shape_residuals[start:stop], dtype=np.float32)
            shape_numerator += float(
                np.sum(decoded.astype(np.float64) * target_residual.astype(np.float64))
            )
            shape_denominator += float(np.sum(decoded.astype(np.float64) ** 2))
        alpha_shape = float(
            np.clip(
                shape_numerator / max(shape_denominator, 1e-30), 0.0, 1.5
            )
        )
        assigned_power = np.clip(
            power_residuals[permutation], -power_clip, power_clip
        )
        predicted_power = np.sum(
            weights * assigned_power[neighbour_rows], axis=1
        ).astype(np.float32)
        clipped_power_target = np.clip(power_residuals, -power_clip, power_clip)
        alpha_power = _fit_scalar_shrinkage(predicted_power, clipped_power_target)
        assigned_outage = outage_labels[permutation]
        predicted_outage_probability = np.sum(
            weights * assigned_outage[neighbour_rows], axis=1
        ).astype(np.float32)
        calibration_modes[mode] = {
            "alpha_shape": alpha_shape,
            "alpha_power": alpha_power,
            "training_latent_nmse": float(
                np.sum(
                    (predicted_latents.astype(np.float64) - latent_array.astype(np.float64))
                    ** 2
                )
                / max(np.sum(latent_array.astype(np.float64) ** 2), 1e-30)
            ),
            "training_clipped_power_rmse": float(
                np.sqrt(
                    np.mean(
                        (
                            alpha_power * predicted_power
                            - clipped_power_target
                        ).astype(np.float64)
                        ** 2
                    )
                )
            ),
            "training_outage_brier": float(
                np.mean(
                    (predicted_outage_probability - outage_labels).astype(np.float64)
                    ** 2
                )
            ),
        }

    calibration = {
        "completed_at": utc_now(),
        "k": k,
        "rank": rank,
        "permutation_seed": permutation_seed,
        "power_clip": power_clip,
        "outage_threshold": outage_threshold,
        "outage_probability_threshold": outage_probability_threshold,
        "fit_scope": "leave-one-out training positions only",
        "modes": calibration_modes,
    }
    save_json(work_dir / CALIBRATION_FILENAME, calibration)

    result = {
        "completed_at": utc_now(),
        "rank": rank,
        "oversample": oversample,
        "niter": niter,
        "device": device,
        "seed": seed,
        "explained_training_shape_residual_energy_ratio": explained_ratio,
        "basis_fit_scope": "normalized leave-one-out training shape residuals only",
        "shape_residual_definition": "true normalized target minus frozen-v2 normalized target",
        "power_residual_definition": "true log10 RMS minus frozen-v2 log10 RMS, modeled separately",
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(val_indices)),
        "target_dimension": int(targets.shape[1]),
        "backbone_checkpoint": str(backbone_checkpoint),
        "backbone_sha256": _sha256(backbone_checkpoint),
        "backbone_selected_epoch": int(selected["best_epoch"]),
        "backbone_selected_score": float(selected["best_validation_full_score"]),
        "shape_residual_row_rms": {
            "mean": float(np.mean(shape_row_rms)),
            "median": float(np.median(shape_row_rms)),
            "q90": float(np.quantile(shape_row_rms, 0.9)),
            "q99": float(np.quantile(shape_row_rms, 0.99)),
            "max": float(np.max(shape_row_rms)),
        },
        "power_residual": {
            "mean": float(np.mean(power_residuals)),
            "median": float(np.median(power_residuals)),
            "std": float(np.std(power_residuals)),
            "q01": float(np.quantile(power_residuals, 0.01)),
            "q99": float(np.quantile(power_residuals, 0.99)),
            "min": float(np.min(power_residuals)),
            "max": float(np.max(power_residuals)),
            "outage_count": int(np.sum(outage_labels)),
        },
        "calibration": calibration_modes,
        "basis_file": str(work_dir / SHAPE_BASIS_FILENAME),
        "base_targets_file": str(work_dir / BASE_TARGET_FILENAME),
        "base_power_file": str(work_dir / BASE_POWER_FILENAME),
        "shape_residuals_file": str(work_dir / SHAPE_RESIDUAL_FILENAME),
        "shape_latents_file": str(work_dir / SHAPE_LATENT_FILENAME),
        "power_residuals_file": str(work_dir / POWER_RESIDUAL_FILENAME),
    }
    save_json(work_dir / SHAPE_BASIS_FIT_FILENAME, result)
    del base_targets, base_power, shape_residuals, shape_latents
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _metric_result(
    method: str,
    metrics: StreamingCompetitionMetrics,
    *,
    validation_count: int,
    extra: dict[str, Any],
    elapsed_seconds: float,
) -> dict[str, Any]:
    result = metrics.compute()
    result.update(
        {
            "method": method,
            "completed_at": utc_now(),
            "validation_indices_count": validation_count,
            "elapsed_seconds": elapsed_seconds,
            **extra,
        }
    )
    return result


def evaluate_robust_oracles(
    work_dir: Path,
    *,
    batch_size: int,
    limit: int,
) -> dict[str, dict[str, Any]]:
    work_dir = work_dir.resolve()
    manifest, split, _, targets, log_rms, delay_indices = _training_arrays(work_dir)
    source = _required_source_paths(Path(manifest["project_root"]))
    channels = np.load(source["train_channel"], mmap_mode="r", allow_pickle=False)
    original_indices = np.asarray(split["original_indices"], dtype=np.int64)
    val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    if limit > 0:
        val_indices = val_indices[:limit]
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_power = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )
    basis = _load_basis(work_dir)
    rank = int(basis["components"].shape[0])
    metric_sets = {
        "shape": StreamingCompetitionMetrics(),
        "power": StreamingCompetitionMetrics(),
        "joint": StreamingCompetitionMetrics(),
    }
    started = time.time()
    for start in range(0, len(val_indices), batch_size):
        stop = min(len(val_indices), start + batch_size)
        query = val_indices[start:stop]
        base_target = np.asarray(base_targets[query], dtype=np.float32)
        true_target = np.asarray(targets[query], dtype=np.float32)
        shape_residual = true_target - base_target
        latent = (shape_residual - basis["mean"]) @ basis["components"].T
        reconstructed_shape = basis["mean"] + latent @ basis["components"]
        shape_target = base_target + reconstructed_shape
        predictions = {
            "shape": normalized_target_to_channel_np(
                shape_target, np.asarray(base_power[query]), delay_indices
            ),
            "power": normalized_target_to_channel_np(
                base_target, np.asarray(log_rms[query]), delay_indices
            ),
            "joint": normalized_target_to_channel_np(
                shape_target, np.asarray(log_rms[query]), delay_indices
            ),
        }
        for offset, local_idx in enumerate(query):
            true_channel = np.asarray(channels[int(original_indices[int(local_idx)])])
            for name in metric_sets:
                metric_sets[name].update(true_channel, predictions[name][offset])
        print(
            f"evaluate robust oracles {stop}/{len(val_indices)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    results: dict[str, dict[str, Any]] = {}
    for name, metrics in metric_sets.items():
        method = f"robust-{name}-oracle-v5"
        result = _metric_result(
            method,
            metrics,
            validation_count=len(val_indices),
            extra={
                "rank": rank,
                "basis_fit_scope": "normalized leave-one-out training shape residuals only",
                "validation_target_usage": "oracle only; never used for fitting or selection",
                "evidence_level": "diagnostic_oracle",
            },
            elapsed_seconds=time.time() - started,
        )
        output = work_dir / f"metrics_{method}_r{rank}.json"
        if output.exists():
            raise FileExistsError(f"{output} already exists; refusing to overwrite")
        save_json(output, result)
        results[name] = result
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def evaluate_shape_component_oracles(
    work_dir: Path,
    *,
    batch_size: int,
    limit: int,
) -> dict[str, dict[str, Any]]:
    """Split the rank-limited shape oracle into angle-delay magnitude and phase.

    All variants keep the frozen-v2 power estimate. Validation truth is used only
    to obtain the already-defined rank-limited diagnostic shape reconstruction.
    """
    work_dir = work_dir.resolve()
    manifest, split, _, targets, _, delay_indices = _training_arrays(work_dir)
    source = _required_source_paths(Path(manifest["project_root"]))
    channels = np.load(source["train_channel"], mmap_mode="r", allow_pickle=False)
    original_indices = np.asarray(split["original_indices"], dtype=np.int64)
    val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    if limit > 0:
        val_indices = val_indices[:limit]
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_power = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )
    basis = _load_basis(work_dir)
    rank = int(basis["components"].shape[0])
    metric_sets = {
        "magnitude": StreamingCompetitionMetrics(),
        "phase": StreamingCompetitionMetrics(),
        "complex-reference": StreamingCompetitionMetrics(),
    }
    started = time.time()
    for start in range(0, len(val_indices), batch_size):
        stop = min(len(val_indices), start + batch_size)
        query = val_indices[start:stop]
        base_target = np.asarray(base_targets[query], dtype=np.float32)
        true_target = np.asarray(targets[query], dtype=np.float32)
        shape_residual = true_target - base_target
        latent = (shape_residual - basis["mean"]) @ basis["components"].T
        reconstructed_shape = basis["mean"] + latent @ basis["components"]
        shape_target = base_target + reconstructed_shape
        component_targets = {
            "magnitude": _compose_magnitude_phase_target(
                shape_target, base_target, len(delay_indices)
            ),
            "phase": _compose_magnitude_phase_target(
                base_target, shape_target, len(delay_indices)
            ),
            "complex-reference": shape_target,
        }
        predictions = {
            name: normalized_target_to_channel_np(
                component_target,
                np.asarray(base_power[query]),
                delay_indices,
            )
            for name, component_target in component_targets.items()
        }
        for offset, local_idx in enumerate(query):
            true_channel = np.asarray(channels[int(original_indices[int(local_idx)])])
            for name in metric_sets:
                metric_sets[name].update(true_channel, predictions[name][offset])
        print(
            f"evaluate shape-component oracles {stop}/{len(val_indices)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    results: dict[str, dict[str, Any]] = {}
    for name, metrics in metric_sets.items():
        method = f"robust-shape-{name}-oracle-v6"
        result = _metric_result(
            method,
            metrics,
            validation_count=len(val_indices),
            extra={
                "rank": rank,
                "power_source": "frozen-v2 prediction",
                "component_domain": "normalized cropped angle-delay channel",
                "basis_fit_scope": "normalized leave-one-out training shape residuals only",
                "validation_target_usage": "diagnostic oracle only; never used for fitting or selection",
                "evidence_level": "diagnostic_oracle",
            },
            elapsed_seconds=time.time() - started,
        )
        output = work_dir / f"metrics_{method}_r{rank}.json"
        if output.exists():
            raise FileExistsError(f"{output} already exists; refusing to overwrite")
        save_json(output, result)
        results[name] = result
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def evaluate_robust_residual_map(
    work_dir: Path,
    *,
    variant: str,
    shuffled: bool,
    batch_size: int,
    limit: int,
) -> dict[str, Any]:
    if variant not in {"shape", "power", "joint"}:
        raise ValueError("variant must be shape, power, or joint")
    work_dir = work_dir.resolve()
    manifest, split, positions, targets, log_rms, delay_indices = _training_arrays(
        work_dir
    )
    source = _required_source_paths(Path(manifest["project_root"]))
    channels = np.load(source["train_channel"], mmap_mode="r", allow_pickle=False)
    original_indices = np.asarray(split["original_indices"], dtype=np.int64)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    if limit > 0:
        val_indices = val_indices[:limit]
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_power = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )
    shape_latents = np.load(
        work_dir / SHAPE_LATENT_FILENAME, mmap_mode="r", allow_pickle=False
    )
    power_residuals = np.load(
        work_dir / POWER_RESIDUAL_FILENAME, mmap_mode="r", allow_pickle=False
    )
    basis = _load_basis(work_dir)
    calibration = json.loads((work_dir / CALIBRATION_FILENAME).read_text("utf-8"))
    mode = "shuffled" if shuffled else "true"
    mode_config = calibration["modes"][mode]
    permutation = np.arange(len(train_indices), dtype=np.int64)
    if shuffled:
        permutation = np.random.default_rng(
            int(calibration["permutation_seed"])
        ).permutation(len(train_indices))
    assigned_latents = np.asarray(shape_latents[permutation], dtype=np.float32)
    assigned_power = np.clip(
        np.asarray(power_residuals[permutation], dtype=np.float32),
        -float(calibration["power_clip"]),
        float(calibration["power_clip"]),
    )
    assigned_outage = (
        np.asarray(log_rms[train_indices[permutation]], dtype=np.float32)
        <= float(calibration["outage_threshold"])
    ).astype(np.float32)
    neighbours, distances, _ = _make_graph_features(
        positions,
        val_indices,
        train_indices,
        int(calibration["k"]),
        np.asarray(manifest["bs_position"], dtype=np.float32),
        exclude_same_index=False,
    )
    train_row_lookup = np.full(len(positions), -1, dtype=np.int64)
    train_row_lookup[train_indices] = np.arange(len(train_indices), dtype=np.int64)
    neighbour_rows = train_row_lookup[neighbours]
    if np.any(neighbour_rows < 0):
        raise RuntimeError("validation neighbour is outside training split")
    weights = _inverse_distance_weights_np(distances)
    metrics = StreamingCompetitionMetrics()
    started = time.time()
    outage_predictions = 0
    for start in range(0, len(val_indices), batch_size):
        stop = min(len(val_indices), start + batch_size)
        query = val_indices[start:stop]
        rows = neighbour_rows[start:stop]
        weight = weights[start:stop]
        prediction_target = np.asarray(base_targets[query], dtype=np.float32).copy()
        prediction_power = np.asarray(base_power[query], dtype=np.float32).copy()
        if variant in {"shape", "joint"}:
            predicted_latent = np.sum(
                weight[:, :, None] * assigned_latents[rows], axis=1
            )
            predicted_shape = basis["mean"] + predicted_latent @ basis["components"]
            prediction_target += float(mode_config["alpha_shape"]) * predicted_shape
        if variant in {"power", "joint"}:
            predicted_power_residual = np.sum(
                weight * assigned_power[rows], axis=1
            )
            prediction_power += float(mode_config["alpha_power"]) * predicted_power_residual
            outage_probability = np.sum(weight * assigned_outage[rows], axis=1)
            outage_mask = outage_probability >= float(
                calibration["outage_probability_threshold"]
            )
            prediction_power[outage_mask] = -12.0
            outage_predictions += int(np.sum(outage_mask))
            prediction_power = np.clip(prediction_power, -12.0, -3.0)
        prediction_channel = normalized_target_to_channel_np(
            prediction_target, prediction_power, delay_indices
        )
        for offset, prediction in enumerate(prediction_channel):
            local_idx = int(query[offset])
            true_channel = np.asarray(channels[int(original_indices[local_idx])])
            metrics.update(true_channel, prediction)
        print(
            f"evaluate robust map {variant} {mode} {stop}/{len(val_indices)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    method = f"robust-residual-map-v5-{variant}"
    if shuffled:
        method += "-shuffled"
    result = _metric_result(
        method,
        metrics,
        validation_count=len(val_indices),
        extra={
            "candidate_scope": "training split only",
            "basis_fit_scope": "normalized leave-one-out training shape residuals only",
            "rank": int(basis["components"].shape[0]),
            "k": int(calibration["k"]),
            "map_mode": mode,
            "permutation_seed": int(calibration["permutation_seed"]),
            "alpha_shape": float(mode_config["alpha_shape"]),
            "alpha_power": float(mode_config["alpha_power"]),
            "power_clip": float(calibration["power_clip"]),
            "outage_probability_threshold": float(
                calibration["outage_probability_threshold"]
            ),
            "predicted_outage_count": outage_predictions,
            "evidence_level": "exploratory_single_split",
        },
        elapsed_seconds=time.time() - started,
    )
    output = work_dir / f"metrics_{method}.json"
    if output.exists():
        raise FileExistsError(f"{output} already exists; refusing to overwrite")
    save_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
