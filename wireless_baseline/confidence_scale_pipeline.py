from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .global_phase_pipeline import (
    PHASE_CHECKPOINT_FILENAME,
    PHASE_TARGET_FILENAME,
    _fit_radial_phase,
    _blend_phase,
    _predict_radial,
)
from .local_neural import nearest_training_neighbours
from .local_pipeline import _training_arrays
from .metrics import StreamingCompetitionMetrics
from .pipeline import _required_source_paths, save_json, utc_now
from .pointcloud_gate_pipeline import (
    POINTCLOUD_FEATURE_FILENAME,
    _basic_geometry,
    _phase_nmse_components,
)
from .robust_map_pipeline import BASE_POWER_FILENAME, BASE_TARGET_FILENAME
from .transforms import normalized_target_to_channel_np


CALIBRATION_FILENAME = "confidence_scale_v10.json"
MODEL_FILENAME = "confidence_scale_v10.npz"
POINTCLOUD_COLUMNS = np.asarray([0, 1, 2, 4, 5, 6, 7, 8], dtype=np.int64)
POINTCLOUD_COLUMN_NAMES = [
    "los_min_clearance",
    "los_fraction_lt_0p3",
    "los_fraction_lt_0p5",
    "los_obstructed_0p5",
    "los_first_obstruction_fraction",
    "nearest_wall_distance",
    "wall_points_within_5m",
    "wall_points_within_10m",
]


def _fit_weighted_ridge(
    features: np.ndarray,
    target: np.ndarray,
    weight: np.ndarray,
    rows: np.ndarray,
    alpha: float,
) -> dict[str, np.ndarray | float]:
    x = np.asarray(features[rows], dtype=np.float64)
    y = np.asarray(target[rows], dtype=np.float64)
    w = np.asarray(weight[rows], dtype=np.float64)
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    std[std < 1e-8] = 1.0
    normalized = (x - mean) / std
    design = np.concatenate([np.ones((len(x), 1)), normalized], axis=1)
    safe_weight = np.maximum(w / max(float(np.mean(w)), 1e-30), 1e-12)
    gram = design.T @ (safe_weight[:, None] * design)
    penalty = np.eye(design.shape[1], dtype=np.float64) * float(alpha)
    penalty[0, 0] = 0.0
    rhs = design.T @ (safe_weight * y)
    try:
        coefficient = np.linalg.solve(gram + penalty, rhs)
    except np.linalg.LinAlgError:
        coefficient = np.linalg.lstsq(gram + penalty, rhs, rcond=None)[0]
    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "intercept": float(coefficient[0]),
        "coefficient": coefficient[1:].astype(np.float32),
        "alpha": float(alpha),
    }


def _predict_weighted_ridge(
    model: dict[str, np.ndarray | float], features: np.ndarray
) -> np.ndarray:
    normalized = (
        np.asarray(features, dtype=np.float32)
        - np.asarray(model["mean"], dtype=np.float32)
    ) / np.asarray(model["std"], dtype=np.float32)
    return (
        float(model["intercept"])
        + normalized @ np.asarray(model["coefficient"], dtype=np.float32)
    ).astype(np.float32)


def _scale_nmse(
    scale: np.ndarray,
    phase: np.ndarray,
    offset: np.ndarray,
    cross: np.ndarray,
) -> np.ndarray:
    pred_ratio = offset - 1.0
    agreement = np.real(np.conj(phase) * cross)
    return np.maximum(1.0 + scale * scale * pred_ratio - scale * agreement, 0.0)


def _global_nmse(nmse: np.ndarray, true_energy: np.ndarray) -> float:
    return float(
        np.sum(np.asarray(true_energy, dtype=np.float64) * nmse)
        / max(float(np.sum(true_energy)), 1e-30)
    )


def _select_ridge_alpha(
    features: np.ndarray,
    target_scale: np.ndarray,
    pred_energy: np.ndarray,
    radial: np.ndarray,
    offset: np.ndarray,
    cross: np.ndarray,
    true_energy: np.ndarray,
    fit_rows: np.ndarray,
    validation_rows: np.ndarray,
    *,
    scale_floor: float,
    scale_ceiling: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trials = []
    best: dict[str, Any] | None = None
    for alpha in (0.0, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
        model = _fit_weighted_ridge(
            features, target_scale, pred_energy, fit_rows, alpha
        )
        scale = np.clip(
            _predict_weighted_ridge(model, features[validation_rows]),
            scale_floor,
            scale_ceiling,
        )
        nmse = _scale_nmse(
            scale,
            radial[validation_rows],
            offset[validation_rows],
            cross[validation_rows],
        )
        trial = {
            "alpha": alpha,
            "inner_validation_global_nmse": _global_nmse(
                nmse, true_energy[validation_rows]
            ),
            "inner_validation_position_nmse_q90": float(np.quantile(nmse, 0.9)),
            "inner_validation_scale_mean": float(np.mean(scale)),
            "inner_validation_scale_min": float(np.min(scale)),
            "inner_validation_scale_max": float(np.max(scale)),
        }
        trials.append(trial)
        if best is None or (
            trial["inner_validation_global_nmse"],
            trial["inner_validation_position_nmse_q90"],
        ) < (
            best["inner_validation_global_nmse"],
            best["inner_validation_position_nmse_q90"],
        ):
            best = trial
    assert best is not None
    return best, trials


def _energy_radial_fit(
    range_delta: np.ndarray,
    offset: np.ndarray,
    cross: np.ndarray,
    true_energy: np.ndarray,
    rows: np.ndarray,
    *,
    k_max: float,
    k_step: float,
) -> tuple[float, complex, np.ndarray, np.ndarray, float]:
    correlation = 0.5 * cross * true_energy
    importance = np.abs(correlation)
    target_phase = np.divide(
        correlation,
        importance,
        out=np.ones_like(correlation),
        where=importance > 1e-30,
    )
    k, bias, resultant = _fit_radial_phase(
        range_delta[rows],
        target_phase[rows],
        importance[rows],
        k_max=k_max,
        k_step=k_step,
    )
    radial = _predict_radial(range_delta, k, bias)
    pred_energy = (offset - 1.0) * true_energy
    target_scale = np.real(np.conj(radial) * correlation) / np.maximum(
        pred_energy, 1e-30
    )
    constant_scale = float(
        np.sum(np.real(np.conj(radial[rows]) * correlation[rows]))
        / max(float(np.sum(pred_energy[rows])), 1e-30)
    )
    return k, bias, radial, target_scale, constant_scale


def _pack_model(prefix: str, model: dict[str, np.ndarray | float], output: dict[str, Any]) -> None:
    output[f"{prefix}_mean"] = model["mean"]
    output[f"{prefix}_std"] = model["std"]
    output[f"{prefix}_coefficient"] = model["coefficient"]
    output[f"{prefix}_intercept"] = np.asarray(model["intercept"], dtype=np.float32)
    output[f"{prefix}_alpha"] = np.asarray(model["alpha"], dtype=np.float32)


def _unpack_model(prefix: str, checkpoint: Any) -> dict[str, np.ndarray | float]:
    return {
        "mean": np.asarray(checkpoint[f"{prefix}_mean"], dtype=np.float32),
        "std": np.asarray(checkpoint[f"{prefix}_std"], dtype=np.float32),
        "coefficient": np.asarray(
            checkpoint[f"{prefix}_coefficient"], dtype=np.float32
        ),
        "intercept": float(checkpoint[f"{prefix}_intercept"]),
        "alpha": float(checkpoint[f"{prefix}_alpha"]),
    }


def fit_confidence_scale(
    work_dir: Path,
    *,
    seed: int,
    permutation_seed: int,
    inner_validation_fraction: float,
    k_max: float,
    k_step: float,
    scale_floor: float,
    scale_ceiling: float,
) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    existing = [
        name
        for name in (CALIBRATION_FILENAME, MODEL_FILENAME)
        if (work_dir / name).exists()
    ]
    if existing:
        raise FileExistsError(f"confidence-scale artifacts already exist: {existing}")
    manifest, split, positions, targets, true_log_rms, _ = _training_arrays(work_dir)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    phase_data = np.load(work_dir / PHASE_TARGET_FILENAME, allow_pickle=False)
    valid_rows = np.flatnonzero(np.asarray(phase_data["train_valid"], dtype=bool))
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_power = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )
    offset, cross = _phase_nmse_components(
        targets, base_targets, true_log_rms, base_power, train_indices
    )
    true_energy = 256 * 4 * 192 * np.power(
        10.0, 2.0 * np.asarray(true_log_rms[train_indices], dtype=np.float64)
    )
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    train_anchor, _ = nearest_training_neighbours(
        positions, train_indices, train_indices, 1, exclude_same_index=True
    )
    basic, range_delta = _basic_geometry(
        positions, train_indices, train_anchor[:, 0], bs_position
    )
    pointcloud = np.load(
        work_dir / POINTCLOUD_FEATURE_FILENAME, allow_pickle=False
    )["features"]
    point_features = np.asarray(pointcloud[train_indices][:, POINTCLOUD_COLUMNS])
    combined = np.concatenate([basic, point_features], axis=1).astype(np.float32)
    if not np.isfinite(combined).all():
        raise ValueError("confidence-scale features contain NaN or Inf")

    rng = np.random.default_rng(seed)
    order = rng.permutation(valid_rows)
    inner_count = max(1, int(round(len(valid_rows) * inner_validation_fraction)))
    inner_validation_rows = np.sort(order[:inner_count])
    inner_fit_rows = np.sort(order[inner_count:])
    inner_k, inner_bias, inner_radial, inner_target_scale, inner_constant = (
        _energy_radial_fit(
            range_delta,
            offset,
            cross,
            true_energy,
            inner_fit_rows,
            k_max=k_max,
            k_step=k_step,
        )
    )
    pred_energy = (offset - 1.0) * true_energy
    basic_selected, basic_trials = _select_ridge_alpha(
        basic,
        inner_target_scale,
        pred_energy,
        inner_radial,
        offset,
        cross,
        true_energy,
        inner_fit_rows,
        inner_validation_rows,
        scale_floor=scale_floor,
        scale_ceiling=scale_ceiling,
    )
    point_selected, point_trials = _select_ridge_alpha(
        combined,
        inner_target_scale,
        pred_energy,
        inner_radial,
        offset,
        cross,
        true_energy,
        inner_fit_rows,
        inner_validation_rows,
        scale_floor=scale_floor,
        scale_ceiling=scale_ceiling,
    )
    inner_constant_nmse = _scale_nmse(
        np.full(len(inner_validation_rows), np.clip(inner_constant, scale_floor, scale_ceiling)),
        inner_radial[inner_validation_rows],
        offset[inner_validation_rows],
        cross[inner_validation_rows],
    )

    full_k, full_bias, full_radial, full_target_scale, full_constant = (
        _energy_radial_fit(
            range_delta,
            offset,
            cross,
            true_energy,
            valid_rows,
            k_max=k_max,
            k_step=k_step,
        )
    )
    basic_model = _fit_weighted_ridge(
        basic,
        full_target_scale,
        pred_energy,
        valid_rows,
        float(basic_selected["alpha"]),
    )
    point_model = _fit_weighted_ridge(
        combined,
        full_target_scale,
        pred_energy,
        valid_rows,
        float(point_selected["alpha"]),
    )
    shuffled_combined = combined.copy()
    shuffled_combined[valid_rows, len(basic[0]) :] = shuffled_combined[
        np.random.default_rng(permutation_seed).permutation(valid_rows),
        len(basic[0]) :,
    ]
    shuffled_model = _fit_weighted_ridge(
        shuffled_combined,
        full_target_scale,
        pred_energy,
        valid_rows,
        float(point_selected["alpha"]),
    )
    packed: dict[str, Any] = {
        "radial_k": np.asarray(full_k, dtype=np.float64),
        "radial_bias": np.asarray([full_bias.real, full_bias.imag], dtype=np.float64),
        "constant_scale": np.asarray(
            np.clip(full_constant, scale_floor, scale_ceiling), dtype=np.float32
        ),
        "scale_floor": np.asarray(scale_floor, dtype=np.float32),
        "scale_ceiling": np.asarray(scale_ceiling, dtype=np.float32),
        "permutation_seed": np.asarray(permutation_seed, dtype=np.int64),
        "validation_indices": val_indices,
    }
    _pack_model("basic", basic_model, packed)
    _pack_model("point", point_model, packed)
    _pack_model("shuffled", shuffled_model, packed)
    np.savez(work_dir / MODEL_FILENAME, **packed)

    result = {
        "completed_at": utc_now(),
        "fit_scope": "radial phase, scale targets, ridge strengths, and normalizers use training positions only",
        "outer_validation_target_usage": "none during fit or selection",
        "train_samples": int(len(train_indices)),
        "valid_train_samples": int(len(valid_rows)),
        "inner_fit_samples": int(len(inner_fit_rows)),
        "inner_validation_samples": int(len(inner_validation_rows)),
        "scale_bounds": [scale_floor, scale_ceiling],
        "inner_energy_radial": {
            "k": inner_k,
            "bias": [inner_bias.real, inner_bias.imag],
            "constant_scale": inner_constant,
            "constant_inner_validation_global_nmse": _global_nmse(
                inner_constant_nmse, true_energy[inner_validation_rows]
            ),
        },
        "basic_scale": {"selected": basic_selected, "trials": basic_trials},
        "pointcloud_scale": {
            "selected": point_selected,
            "trials": point_trials,
            "pointcloud_columns": POINTCLOUD_COLUMN_NAMES,
        },
        "full_energy_radial": {
            "k": full_k,
            "bias": [full_bias.real, full_bias.imag],
            "constant_scale": full_constant,
        },
        "shuffled_control": {
            "permutation_seed": permutation_seed,
            "validation_permutation_seed": permutation_seed + 1,
            "ridge_alpha_matched_to_pointcloud": float(point_selected["alpha"]),
        },
        "evidence_level": "exploratory_post_hoc_single_outer_split",
    }
    save_json(work_dir / CALIBRATION_FILENAME, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def evaluate_confidence_scale(
    work_dir: Path,
    *,
    batch_size: int,
    limit: int,
) -> dict[str, dict[str, Any]]:
    import torch

    work_dir = work_dir.resolve()
    manifest, split, positions, _, _, delay_indices = _training_arrays(work_dir)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    full_val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    val_indices = full_val_indices[:limit] if limit > 0 else full_val_indices
    checkpoint = np.load(work_dir / MODEL_FILENAME, allow_pickle=False)
    if not np.array_equal(full_val_indices, checkpoint["validation_indices"]):
        raise RuntimeError("confidence-scale checkpoint does not match validation split")
    outputs = [
        work_dir / f"metrics_confidence-scale-v10-{name}.json"
        for name in (
            "v2-reference",
            "v8-radial-reference",
            "energy-radial-constant",
            "basic-ridge-scale",
            "pointcloud-ridge-scale",
            "pointcloud-ridge-scale-shuffled",
        )
    ]
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(f"confidence-scale metric artifacts already exist: {existing}")
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    anchor, _ = nearest_training_neighbours(
        positions, val_indices, train_indices, 1, exclude_same_index=False
    )
    basic, range_delta = _basic_geometry(
        positions, val_indices, anchor[:, 0], bs_position
    )
    pointcloud = np.load(
        work_dir / POINTCLOUD_FEATURE_FILENAME, allow_pickle=False
    )["features"]
    point_features = np.asarray(pointcloud[val_indices][:, POINTCLOUD_COLUMNS])
    combined = np.concatenate([basic, point_features], axis=1).astype(np.float32)
    floor = float(checkpoint["scale_floor"])
    ceiling = float(checkpoint["scale_ceiling"])
    basic_scale = np.clip(
        _predict_weighted_ridge(_unpack_model("basic", checkpoint), basic),
        floor,
        ceiling,
    )
    point_scale = np.clip(
        _predict_weighted_ridge(_unpack_model("point", checkpoint), combined),
        floor,
        ceiling,
    )
    shuffled_combined = combined.copy()
    shuffled_combined[:, len(basic[0]) :] = shuffled_combined[
        np.random.default_rng(int(checkpoint["permutation_seed"]) + 1).permutation(
            len(val_indices)
        ),
        len(basic[0]) :,
    ]
    shuffled_scale = np.clip(
        _predict_weighted_ridge(
            _unpack_model("shuffled", checkpoint), shuffled_combined
        ),
        floor,
        ceiling,
    )
    bias_value = np.asarray(checkpoint["radial_bias"], dtype=np.float64)
    energy_radial = _predict_radial(
        range_delta,
        float(checkpoint["radial_k"]),
        complex(float(bias_value[0]), float(bias_value[1])),
    )
    v8 = torch.load(
        work_dir / PHASE_CHECKPOINT_FILENAME,
        map_location="cpu",
        weights_only=False,
    )
    v8_bias_value = np.asarray(v8["radial_bias"], dtype=np.float64)
    v8_phase = _blend_phase(_predict_radial(
        range_delta,
        float(v8["radial_k"]),
        complex(float(v8_bias_value[0]), float(v8_bias_value[1])),
    ), float(v8["radial_alpha"]))
    variants = {
        "v2-reference": (np.ones(len(val_indices), dtype=np.complex64), np.ones(len(val_indices))),
        "v8-radial-reference": (v8_phase, np.ones(len(val_indices))),
        "energy-radial-constant": (
            energy_radial,
            np.full(len(val_indices), float(checkpoint["constant_scale"])),
        ),
        "basic-ridge-scale": (energy_radial, basic_scale),
        "pointcloud-ridge-scale": (energy_radial, point_scale),
        "pointcloud-ridge-scale-shuffled": (energy_radial, shuffled_scale),
    }
    metric_sets = {name: StreamingCompetitionMetrics() for name in variants}
    source = _required_source_paths(Path(manifest["project_root"]))
    channels = np.load(source["train_channel"], mmap_mode="r", allow_pickle=False)
    original_indices = np.asarray(split["original_indices"], dtype=np.int64)
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_power = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )
    started = time.time()
    for start in range(0, len(val_indices), batch_size):
        stop = min(len(val_indices), start + batch_size)
        query = val_indices[start:stop]
        prediction = normalized_target_to_channel_np(
            np.asarray(base_targets[query], dtype=np.float32),
            np.asarray(base_power[query], dtype=np.float32),
            delay_indices,
        )
        true = np.stack(
            [
                np.asarray(channels[int(original_indices[int(local_idx)])])
                for local_idx in query
            ]
        )
        for name, (phase, scale) in variants.items():
            corrected = (
                prediction
                * phase[start:stop, None, None, None]
                * scale[start:stop, None, None, None]
            )
            for offset in range(len(query)):
                metric_sets[name].update(true[offset], corrected[offset])
        print(
            f"evaluate confidence scale {stop}/{len(val_indices)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    calibration = json.loads(
        (work_dir / CALIBRATION_FILENAME).read_text(encoding="utf-8")
    )
    results: dict[str, dict[str, Any]] = {}
    for name, metrics in metric_sets.items():
        _, scale = variants[name]
        result = metrics.compute()
        result.update(
            {
                "method": f"confidence-scale-v10-{name}",
                "completed_at": utc_now(),
                "validation_indices_count": int(len(val_indices)),
                "candidate_scope": "training split only",
                "outer_validation_target_usage": "evaluation only; never used for fitting or selection",
                "scale_mean": float(np.mean(scale)),
                "scale_min": float(np.min(scale)),
                "scale_max": float(np.max(scale)),
                "scale_floor_count": int(np.sum(scale <= floor + 1e-7)),
                "evidence_level": "exploratory_post_hoc_single_outer_split",
                "elapsed_seconds": time.time() - started,
            }
        )
        save_json(work_dir / f"metrics_{result['method']}.json", result)
        results[name] = result
    print(json.dumps({"calibration": calibration, "metrics": results}, ensure_ascii=False, indent=2))
    return results
