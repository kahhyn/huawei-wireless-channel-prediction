from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from .bounded_pas_predictor_pipeline import _v10_phase_scale
from .confidence_scale_pipeline import (
    MODEL_FILENAME as V10_MODEL_FILENAME,
    POINTCLOUD_COLUMNS,
    _energy_radial_fit,
    _fit_weighted_ridge,
    _global_nmse,
    _predict_weighted_ridge,
    _scale_nmse,
    _unpack_model,
)
from .headroom_attribution_pipeline import _true_channels, _v10_predictions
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
from .global_phase_pipeline import PHASE_TARGET_FILENAME


CHECKPOINT_FILENAME = "nonlinear_confidence_scale_v18.joblib"
CALIBRATION_FILENAME = "nonlinear_confidence_scale_v18.json"
REPORT_FILENAME = "nonlinear_confidence_scale_v18_report.json"
METHODS = (
    "position-tree",
    "pointcloud-tree",
    "pointcloud-tree-shuffled",
)
BLEND_STRENGTHS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
TREE_CONFIGS = (
    {
        "id": "shallow",
        "learning_rate": 0.05,
        "max_iter": 120,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 40,
        "l2_regularization": 1.0,
    },
    {
        "id": "medium",
        "learning_rate": 0.05,
        "max_iter": 180,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 30,
        "l2_regularization": 1.0,
    },
    {
        "id": "smooth",
        "learning_rate": 0.03,
        "max_iter": 240,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 50,
        "l2_regularization": 3.0,
    },
    {
        "id": "regularized",
        "learning_rate": 0.05,
        "max_iter": 160,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 60,
        "l2_regularization": 10.0,
    },
)
SCALE_BOUNDS = (0.1, 1.2)


def _tree_config_dict(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(config["id"]),
        "learning_rate": float(config["learning_rate"]),
        "max_iter": int(config["max_iter"]),
        "max_leaf_nodes": int(config["max_leaf_nodes"]),
        "min_samples_leaf": int(config["min_samples_leaf"]),
        "l2_regularization": float(config["l2_regularization"]),
    }


def _fit_tree_model(
    features: np.ndarray,
    target_scale: np.ndarray,
    sample_weight: np.ndarray,
    rows: np.ndarray,
    config: dict[str, Any],
    *,
    seed: int,
    scale_bounds: tuple[float, float] = SCALE_BOUNDS,
) -> HistGradientBoostingRegressor:
    rows = np.asarray(rows, dtype=np.int64)
    x = np.asarray(features[rows], dtype=np.float64)
    y = np.clip(
        np.asarray(target_scale[rows], dtype=np.float64),
        scale_bounds[0],
        scale_bounds[1],
    )
    weight = np.maximum(
        np.asarray(sample_weight[rows], dtype=np.float64), 0.0
    )
    if len(rows) < 2:
        raise ValueError("tree fitting requires at least two rows")
    if not (
        np.isfinite(x).all()
        and np.isfinite(y).all()
        and np.isfinite(weight).all()
    ):
        raise ValueError("tree fitting arrays contain NaN or Inf")
    mean_weight = float(np.mean(weight))
    if mean_weight <= 1e-30:
        weight = np.ones_like(weight)
    else:
        weight = np.maximum(weight / mean_weight, 1e-12)
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=float(config["learning_rate"]),
        max_iter=int(config["max_iter"]),
        max_leaf_nodes=int(config["max_leaf_nodes"]),
        min_samples_leaf=min(int(config["min_samples_leaf"]), len(rows)),
        l2_regularization=float(config["l2_regularization"]),
        early_stopping=False,
        random_state=int(seed),
    )
    model.fit(x, y, sample_weight=weight)
    return model


def _predict_tree_scale(
    model: HistGradientBoostingRegressor,
    features: np.ndarray,
    scale_bounds: tuple[float, float] = SCALE_BOUNDS,
) -> np.ndarray:
    prediction = np.asarray(
        model.predict(np.asarray(features, dtype=np.float64)),
        dtype=np.float32,
    )
    if not np.isfinite(prediction).all():
        raise ValueError("tree scale prediction contains NaN or Inf")
    return np.clip(
        prediction, scale_bounds[0], scale_bounds[1]
    ).astype(np.float32)


def _blend_scales(
    base_scale: np.ndarray,
    tree_scale: np.ndarray,
    strength: float,
    scale_bounds: tuple[float, float] = SCALE_BOUNDS,
) -> np.ndarray:
    if not 0.0 <= strength <= 1.0:
        raise ValueError("blend strength must be in [0, 1]")
    base = np.asarray(base_scale, dtype=np.float32)
    tree = np.asarray(tree_scale, dtype=np.float32)
    if base.shape != tree.shape:
        raise ValueError("base and tree scales must have matching shapes")
    blended = (1.0 - float(strength)) * base + float(strength) * tree
    return np.clip(
        blended, scale_bounds[0], scale_bounds[1]
    ).astype(np.float32)


def _feature_sets(
    work_dir: Path,
    positions: np.ndarray,
    query_indices: np.ndarray,
    train_indices: np.ndarray,
    bs_position: np.ndarray,
    *,
    exclude_same_index: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    anchor, _ = nearest_training_neighbours(
        positions,
        query_indices,
        train_indices,
        1,
        exclude_same_index=exclude_same_index,
    )
    basic, range_delta = _basic_geometry(
        positions, query_indices, anchor[:, 0], bs_position
    )
    pointcloud = np.load(
        work_dir / POINTCLOUD_FEATURE_FILENAME, allow_pickle=False
    )["features"]
    point = np.asarray(
        pointcloud[query_indices][:, POINTCLOUD_COLUMNS], dtype=np.float32
    )
    combined = np.concatenate([basic, point], axis=1).astype(np.float32)
    if not (
        np.isfinite(basic).all()
        and np.isfinite(combined).all()
        and np.isfinite(range_delta).all()
    ):
        raise ValueError("v18 features contain NaN or Inf")
    return basic.astype(np.float32), combined, range_delta


def _permuted_point_features(
    combined: np.ndarray,
    basic_dim: int,
    row_groups: tuple[np.ndarray, ...],
    *,
    seed: int,
) -> np.ndarray:
    shuffled = np.asarray(combined, dtype=np.float32).copy()
    rng = np.random.default_rng(seed)
    for rows in row_groups:
        rows = np.asarray(rows, dtype=np.int64)
        if len(rows) > 1:
            source = rng.permutation(rows)
            shuffled[rows, basic_dim:] = combined[source, basic_dim:]
    return shuffled


def _select_tree_candidate(
    *,
    features: np.ndarray,
    target_scale: np.ndarray,
    sample_weight: np.ndarray,
    fit_rows: np.ndarray,
    validation_rows: np.ndarray,
    base_scale: np.ndarray,
    phase: np.ndarray,
    offset: np.ndarray,
    cross: np.ndarray,
    true_energy: np.ndarray,
    seed: int,
    configs: tuple[dict[str, Any], ...] = TREE_CONFIGS,
    strengths: tuple[float, ...] = BLEND_STRENGTHS,
    scale_bounds: tuple[float, float] = SCALE_BOUNDS,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    validation_rows = np.asarray(validation_rows, dtype=np.int64)
    base_scale = np.asarray(base_scale, dtype=np.float32)
    if len(base_scale) != len(validation_rows):
        raise ValueError("base scale must align with validation rows")
    base_nmse = _scale_nmse(
        base_scale,
        phase[validation_rows],
        offset[validation_rows],
        cross[validation_rows],
    )
    baseline = {
        "config_id": "identity",
        "strength": 0.0,
        "inner_validation_global_nmse": _global_nmse(
            base_nmse, true_energy[validation_rows]
        ),
        "inner_validation_position_nmse_q90": float(
            np.quantile(base_nmse, 0.9)
        ),
        "eligible": True,
    }
    best = dict(baseline)
    trials: list[dict[str, Any]] = []
    for config_index, raw_config in enumerate(configs):
        config = _tree_config_dict(raw_config)
        model = _fit_tree_model(
            features,
            target_scale,
            sample_weight,
            fit_rows,
            config,
            seed=seed + config_index,
            scale_bounds=scale_bounds,
        )
        tree_scale = _predict_tree_scale(
            model, features[validation_rows], scale_bounds
        )
        for strength in strengths:
            candidate_scale = _blend_scales(
                base_scale, tree_scale, float(strength), scale_bounds
            )
            nmse = _scale_nmse(
                candidate_scale,
                phase[validation_rows],
                offset[validation_rows],
                cross[validation_rows],
            )
            global_nmse = _global_nmse(
                nmse, true_energy[validation_rows]
            )
            q90 = float(np.quantile(nmse, 0.9))
            eligible = q90 <= (
                baseline["inner_validation_position_nmse_q90"] * 1.02
            )
            trial = {
                "config_id": config["id"],
                "config": config,
                "strength": float(strength),
                "inner_validation_global_nmse": global_nmse,
                "inner_validation_position_nmse_q90": q90,
                "tree_scale_mean": float(np.mean(tree_scale)),
                "tree_scale_min": float(np.min(tree_scale)),
                "tree_scale_max": float(np.max(tree_scale)),
                "eligible": bool(eligible),
            }
            trials.append(trial)
            if eligible and global_nmse < (
                float(best["inner_validation_global_nmse"]) - 1e-12
            ):
                best = dict(trial)
    return best, trials


def _fit_selected_models(
    method_features: dict[str, np.ndarray],
    selected: dict[str, dict[str, Any]],
    target_scale: np.ndarray,
    sample_weight: np.ndarray,
    fit_rows: np.ndarray,
    *,
    seed: int,
) -> dict[str, HistGradientBoostingRegressor]:
    models = {}
    for method_index, method in enumerate(METHODS):
        config = selected[method]["config"]
        models[method] = _fit_tree_model(
            method_features[method],
            target_scale,
            sample_weight,
            fit_rows,
            config,
            seed=seed + 100 + method_index,
        )
    return models


def fit_nonlinear_confidence_scale(
    work_dir: Path,
    *,
    seed: int,
    permutation_seed: int,
    inner_validation_fraction: float,
    k_max: float,
    k_step: float,
    max_train_samples: int,
) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    if not 0.0 < inner_validation_fraction < 0.5:
        raise ValueError("inner validation fraction must be in (0, 0.5)")
    outputs = [
        work_dir / CHECKPOINT_FILENAME,
        work_dir / CALIBRATION_FILENAME,
    ]
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite {existing}")
    started = time.time()
    manifest, split, positions, targets, true_log_rms, _ = (
        _training_arrays(work_dir)
    )
    full_train_indices = np.asarray(
        split["train_indices"], dtype=np.int64
    )
    train_indices = (
        full_train_indices[:max_train_samples]
        if max_train_samples > 0
        else full_train_indices
    )
    if len(train_indices) < 16:
        raise ValueError("v18 fitting requires at least 16 training rows")
    outer_validation_indices = np.asarray(
        split["val_indices"], dtype=np.int64
    )
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_power = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )
    offset, cross = _phase_nmse_components(
        targets,
        base_targets,
        true_log_rms,
        base_power,
        train_indices,
    )
    true_energy = 256 * 4 * 192 * np.power(
        10.0,
        2.0 * np.asarray(
            true_log_rms[train_indices], dtype=np.float64
        ),
    )
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    basic, combined, range_delta = _feature_sets(
        work_dir,
        positions,
        train_indices,
        train_indices,
        bs_position,
        exclude_same_index=True,
    )
    phase_data = np.load(
        work_dir / PHASE_TARGET_FILENAME, allow_pickle=False
    )
    valid_mask = np.asarray(phase_data["train_valid"], dtype=bool)[
        : len(train_indices)
    ]
    valid_rows = np.flatnonzero(valid_mask)
    if len(valid_rows) < 12:
        raise ValueError("too few valid v18 training rows")
    order = np.random.default_rng(seed).permutation(valid_rows)
    inner_count = max(
        1, int(round(len(valid_rows) * inner_validation_fraction))
    )
    inner_validation_rows = np.sort(order[:inner_count])
    inner_fit_rows = np.sort(order[inner_count:])
    (
        inner_k,
        inner_bias,
        inner_radial,
        inner_target_scale,
        _,
    ) = _energy_radial_fit(
        range_delta,
        offset,
        cross,
        true_energy,
        inner_fit_rows,
        k_max=k_max,
        k_step=k_step,
    )
    prediction_energy = np.maximum(
        (offset - 1.0) * true_energy, 0.0
    )
    v10_checkpoint = np.load(
        work_dir / V10_MODEL_FILENAME, allow_pickle=False
    )
    v10_bounds = (
        float(v10_checkpoint["scale_floor"]),
        float(v10_checkpoint["scale_ceiling"]),
    )
    if not np.allclose(v10_bounds, SCALE_BOUNDS, rtol=0.0, atol=1e-7):
        raise RuntimeError(
            f"v18 scale bounds {SCALE_BOUNDS} do not match v10 {v10_bounds}"
        )
    v10_model = _unpack_model("point", v10_checkpoint)
    inner_v10_model = _fit_weighted_ridge(
        combined,
        inner_target_scale,
        prediction_energy,
        inner_fit_rows,
        float(v10_model["alpha"]),
    )
    inner_base_scale = np.clip(
        _predict_weighted_ridge(
            inner_v10_model, combined[inner_validation_rows]
        ),
        SCALE_BOUNDS[0],
        SCALE_BOUNDS[1],
    )
    shuffled_inner = _permuted_point_features(
        combined,
        basic.shape[1],
        (inner_fit_rows, inner_validation_rows),
        seed=permutation_seed,
    )
    inner_features = {
        "position-tree": basic,
        "pointcloud-tree": combined,
        "pointcloud-tree-shuffled": shuffled_inner,
    }
    selections: dict[str, dict[str, Any]] = {}
    histories: dict[str, list[dict[str, Any]]] = {}
    for method_index, method in enumerate(METHODS):
        selection, history = _select_tree_candidate(
            features=inner_features[method],
            target_scale=inner_target_scale,
            sample_weight=prediction_energy,
            fit_rows=inner_fit_rows,
            validation_rows=inner_validation_rows,
            base_scale=inner_base_scale,
            phase=inner_radial,
            offset=offset,
            cross=cross,
            true_energy=true_energy,
            seed=seed + 10 * method_index,
        )
        if selection["config_id"] == "identity":
            selection["config_id"] = TREE_CONFIGS[0]["id"]
            selection["config"] = _tree_config_dict(TREE_CONFIGS[0])
        selections[method] = selection
        histories[method] = history

    full_k, full_bias, full_radial, full_target_scale, _ = (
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
    v10_bias_array = np.asarray(
        v10_checkpoint["radial_bias"], dtype=np.float64
    )
    v10_bias = complex(
        float(v10_bias_array[0]), float(v10_bias_array[1])
    )
    radial_matches_v10 = bool(
        np.isclose(
            full_k,
            float(v10_checkpoint["radial_k"]),
            rtol=0.0,
            atol=1e-9,
        )
        and np.isclose(full_bias, v10_bias, rtol=0.0, atol=1e-9)
    )
    if (
        len(train_indices) == len(full_train_indices)
        and not radial_matches_v10
    ):
        raise RuntimeError(
            "full v18 radial phase reconstruction does not match frozen v10"
        )
    shuffled_full = _permuted_point_features(
        combined,
        basic.shape[1],
        (valid_rows,),
        seed=permutation_seed + 1,
    )
    full_features = {
        "position-tree": basic,
        "pointcloud-tree": combined,
        "pointcloud-tree-shuffled": shuffled_full,
    }
    models = _fit_selected_models(
        full_features,
        selections,
        full_target_scale,
        prediction_energy,
        valid_rows,
        seed=seed,
    )
    checkpoint = {
        "models": models,
        "selected_strengths": {
            method: float(selections[method]["strength"])
            for method in METHODS
        },
        "selected_configs": {
            method: selections[method]["config"] for method in METHODS
        },
        "outer_validation_indices": outer_validation_indices,
        "full_train_indices": full_train_indices,
        "train_indices_used": train_indices,
        "permutation_seed": int(permutation_seed),
        "validation_permutation_seed": int(permutation_seed + 2),
        "scale_bounds": SCALE_BOUNDS,
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(checkpoint, work_dir / CHECKPOINT_FILENAME)
    baseline_nmse = _scale_nmse(
        inner_base_scale,
        inner_radial[inner_validation_rows],
        offset[inner_validation_rows],
        cross[inner_validation_rows],
    )
    result = {
        "completed_at": utc_now(),
        "work_dir": str(work_dir),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "joblib": joblib.__version__,
            "platform": platform.platform(),
        },
        "fit_scope": "tree targets, models, configurations, and blend strengths use outer-training positions only",
        "outer_validation_target_usage": "none",
        "train_samples_available": int(len(full_train_indices)),
        "train_samples_used": int(len(train_indices)),
        "valid_train_samples": int(len(valid_rows)),
        "inner_fit_samples": int(len(inner_fit_rows)),
        "inner_validation_samples": int(len(inner_validation_rows)),
        "seed": int(seed),
        "permutation_seed": int(permutation_seed),
        "scale_bounds": list(SCALE_BOUNDS),
        "v10_ridge_alpha": float(v10_model["alpha"]),
        "inner_radial": {
            "k": float(inner_k),
            "bias": [float(inner_bias.real), float(inner_bias.imag)],
        },
        "full_radial_diagnostic": {
            "k": float(full_k),
            "bias": [float(full_bias.real), float(full_bias.imag)],
            "matches_v10_phase": radial_matches_v10,
        },
        "inner_validation_v10_reference": {
            "global_nmse": _global_nmse(
                baseline_nmse, true_energy[inner_validation_rows]
            ),
            "position_nmse_q90": float(
                np.quantile(baseline_nmse, 0.9)
            ),
            "scale_mean": float(np.mean(inner_base_scale)),
            "scale_min": float(np.min(inner_base_scale)),
            "scale_max": float(np.max(inner_base_scale)),
        },
        "tree_configs": [
            _tree_config_dict(config) for config in TREE_CONFIGS
        ],
        "blend_strengths": list(BLEND_STRENGTHS),
        "methods": {
            method: {
                "selected": selections[method],
                "history": histories[method],
            }
            for method in METHODS
        },
        "checkpoint": str(work_dir / CHECKPOINT_FILENAME),
        "elapsed_seconds": time.time() - started,
        "evidence_level": "exploratory_post_hoc_single_outer_split",
        "known_limitation": "single reused inner split and one outer validation split",
    }
    save_json(work_dir / CALIBRATION_FILENAME, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def evaluate_nonlinear_confidence_scale(
    work_dir: Path,
    *,
    batch_size: int,
    limit: int,
) -> dict[str, dict[str, Any]]:
    work_dir = work_dir.resolve()
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    manifest, split, positions, _, _, delay_indices = _training_arrays(
        work_dir
    )
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    full_validation = np.asarray(
        split["val_indices"], dtype=np.int64
    )
    validation = full_validation[:limit] if limit > 0 else full_validation
    formal = limit == 0
    method_names = ("v10-reference", *METHODS)
    if formal:
        outputs = [
            work_dir
            / f"metrics_nonlinear-confidence-scale-v18-{method}.json"
            for method in method_names
        ]
        existing = [str(path) for path in outputs if path.exists()]
        if existing:
            raise FileExistsError(f"refusing to overwrite {existing}")
    checkpoint = joblib.load(work_dir / CHECKPOINT_FILENAME)
    if not np.array_equal(
        full_validation,
        np.asarray(
            checkpoint["outer_validation_indices"], dtype=np.int64
        ),
    ):
        raise RuntimeError("v18 checkpoint does not match validation split")
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    basic, combined, _ = _feature_sets(
        work_dir,
        positions,
        validation,
        train_indices,
        bs_position,
        exclude_same_index=False,
    )
    shuffled = _permuted_point_features(
        combined,
        basic.shape[1],
        (np.arange(len(validation), dtype=np.int64),),
        seed=int(checkpoint["validation_permutation_seed"]),
    )
    features = {
        "position-tree": basic,
        "pointcloud-tree": combined,
        "pointcloud-tree-shuffled": shuffled,
    }
    phase, base_scale, _ = _v10_phase_scale(
        work_dir,
        positions,
        train_indices,
        validation,
        bs_position,
        exclude_same_index=False,
    )
    scales = {"v10-reference": base_scale}
    tree_scales = {}
    for method in METHODS:
        tree_scale = _predict_tree_scale(
            checkpoint["models"][method], features[method]
        )
        tree_scales[method] = tree_scale
        scales[method] = _blend_scales(
            base_scale,
            tree_scale,
            float(checkpoint["selected_strengths"][method]),
        )
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_power = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )
    source = _required_source_paths(Path(manifest["project_root"]))
    channels = np.load(
        source["train_channel"], mmap_mode="r", allow_pickle=False
    )
    original_indices = np.asarray(split["original_indices"], dtype=np.int64)
    accumulators = {
        method: StreamingCompetitionMetrics() for method in method_names
    }
    started = time.time()
    for start in range(0, len(validation), batch_size):
        stop = min(len(validation), start + batch_size)
        rows = validation[start:stop]
        target = _true_channels(channels, original_indices, rows)
        for method in method_names:
            prediction = _v10_predictions(
                rows,
                base_targets,
                base_power,
                delay_indices,
                phase[start:stop],
                scales[method][start:stop],
            )
            accumulators[method].update(target, prediction)
        print(
            f"evaluate v18 {stop}/{len(validation)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    results = {}
    for method in method_names:
        result = accumulators[method].compute()
        result.update(
            {
                "method": f"nonlinear-confidence-scale-v18-{method}",
                "completed_at": utc_now(),
                "validation_indices_count": int(len(validation)),
                "selected_strength": (
                    0.0
                    if method == "v10-reference"
                    else float(
                        checkpoint["selected_strengths"][method]
                    )
                ),
                "selected_config": (
                    None
                    if method == "v10-reference"
                    else checkpoint["selected_configs"][method]
                ),
                "scale_mean": float(np.mean(scales[method])),
                "scale_min": float(np.min(scales[method])),
                "scale_max": float(np.max(scales[method])),
                "tree_scale_mean": (
                    None
                    if method == "v10-reference"
                    else float(np.mean(tree_scales[method]))
                ),
                "outer_validation_target_usage": "evaluation only; never used for fitting or selection",
                "evidence_level": "exploratory_post_hoc_single_outer_split",
                "elapsed_seconds": time.time() - started,
            }
        )
        if formal:
            save_json(
                work_dir
                / f"metrics_nonlinear-confidence-scale-v18-{method}.json",
                result,
            )
        results[method] = result
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def _general_checks(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, bool]:
    return {
        "selected_nonzero_strength": float(
            candidate["selected_strength"]
        )
        > 0.0,
        "composite_gain_at_least_0p0005": float(
            candidate["composite_score"]
        )
        >= float(baseline["composite_score"]) + 0.0005,
        "global_nmse_improves_by_0p005": float(
            candidate["C3_global_NMSE"]
        )
        <= float(baseline["C3_global_NMSE"]) - 0.005,
        "pas_invariant_within_1e_6": abs(
            float(candidate["C1_PAS_cosine"])
            - float(baseline["C1_PAS_cosine"])
        )
        <= 1e-6,
        "pdp_invariant_within_1e_6": abs(
            float(candidate["C2_PDP_cosine"])
            - float(baseline["C2_PDP_cosine"])
        )
        <= 1e-6,
        "q90_no_more_than_2_percent_worse": float(
            candidate["position_NMSE_q90"]
        )
        <= float(baseline["position_NMSE_q90"]) * 1.02,
    }


def report_nonlinear_confidence_scale(
    work_dir: Path,
) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    output = work_dir / REPORT_FILENAME
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    metrics = {}
    for method in ("v10-reference", *METHODS):
        path = (
            work_dir
            / f"metrics_nonlinear-confidence-scale-v18-{method}.json"
        )
        if not path.exists():
            raise FileNotFoundError(path)
        metrics[method] = json.loads(path.read_text(encoding="utf-8"))
    calibration = json.loads(
        (work_dir / CALIBRATION_FILENAME).read_text(encoding="utf-8")
    )
    baseline = metrics["v10-reference"]
    position = metrics["position-tree"]
    pointcloud = metrics["pointcloud-tree"]
    shuffled = metrics["pointcloud-tree-shuffled"]
    position_checks = _general_checks(position, baseline)
    pointcloud_checks = {
        **_general_checks(pointcloud, baseline),
        "beats_position_by_0p0003": float(
            pointcloud["composite_score"]
        )
        >= float(position["composite_score"]) + 0.0003,
        "beats_shuffled_by_0p0003": float(
            pointcloud["composite_score"]
        )
        >= float(shuffled["composite_score"]) + 0.0003,
    }
    if all(pointcloud_checks.values()):
        decision = "retain_pointcloud_nonlinear_confidence_scale"
    elif all(position_checks.values()):
        decision = "retain_position_nonlinear_confidence_scale"
    else:
        decision = "keep_v10_stop_nonlinear_scalar_calibration"
    report = {
        "completed_at": utc_now(),
        "decision": decision,
        "pointcloud_predeclared_checks": pointcloud_checks,
        "position_fallback_checks": position_checks,
        "inner_validation_selected": {
            method: calibration["methods"][method]["selected"]
            for method in METHODS
        },
        "metrics": metrics,
        "evidence_level": "exploratory_post_hoc_single_outer_split",
    }
    save_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report
