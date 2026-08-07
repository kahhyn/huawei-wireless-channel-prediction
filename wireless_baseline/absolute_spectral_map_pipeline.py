from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .bounded_pas_predictor_pipeline import _v10_phase_scale
from .confidence_scale_pipeline import POINTCLOUD_COLUMNS
from .headroom_attribution_pipeline import (
    _apply_descriptor,
    _true_channels,
    _v10_predictions,
)
from .local_pipeline import _training_arrays
from .metrics import StreamingCompetitionMetrics
from .pipeline import _required_source_paths, save_json, utc_now
from .pointcloud_gate_pipeline import POINTCLOUD_FEATURE_FILENAME
from .robust_map_pipeline import BASE_POWER_FILENAME, BASE_TARGET_FILENAME
from .transforms import (
    M_H,
    M_V,
    channel_to_grid_np,
    raw_position_features,
)


CHECKPOINT_FILENAME = "absolute_spectral_map_v17.npz"
CALIBRATION_FILENAME = "absolute_spectral_map_v17.json"
REPORT_FILENAME = "absolute_spectral_map_v17_report.json"
METHODS = (
    "mean-map",
    "position-map",
    "pointcloud-map",
    "pointcloud-map-shuffled",
)
RANK_CANDIDATES = (8, 16, 32, 64)
RIDGE_ALPHA_CANDIDATES = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
STRENGTH_CANDIDATES = (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0)
MASK_BOUNDS = (0.8, 1.25)
PCA_COSINE_GATE = 0.95
SPECTRUM_FLOOR_RATIO = 1e-10


def _normalized_power(power: np.ndarray) -> np.ndarray:
    value = np.asarray(power, dtype=np.float64)
    total = np.sum(value, axis=1, keepdims=True, dtype=np.float64)
    floor = np.maximum(
        total * (SPECTRUM_FLOOR_RATIO / value.shape[1]), 1e-30
    )
    positive = np.maximum(value, 0.0) + floor
    return positive / np.maximum(
        np.sum(positive, axis=1, keepdims=True, dtype=np.float64),
        1e-30,
    )


def _channel_spectral_distributions(
    channel: np.ndarray,
    delay_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    grid = channel_to_grid_np(channel)
    angle = np.fft.fft2(grid, axes=(2, 3), norm="ortho")
    pas_power = np.sum(
        np.abs(angle) ** 2,
        axis=(1, 4, 5),
        dtype=np.float64,
    ).reshape(len(channel), M_V * M_H)
    delay = np.fft.ifft(grid, axis=-1, norm="ortho")
    selected = delay[..., delay_indices]
    pdp_power = np.sum(
        np.abs(selected) ** 2,
        axis=(1, 2, 3, 4),
        dtype=np.float64,
    )
    return _normalized_power(pas_power), _normalized_power(pdp_power)


def _distributions_to_vector(
    pas: np.ndarray,
    pdp: np.ndarray,
) -> np.ndarray:
    pas_log = np.log(np.maximum(pas, 1e-30))
    pdp_log = np.log(np.maximum(pdp, 1e-30))
    pas_clr = pas_log - np.mean(pas_log, axis=1, keepdims=True)
    pdp_clr = pdp_log - np.mean(pdp_log, axis=1, keepdims=True)
    return np.concatenate([pas_clr, pdp_clr], axis=1).astype(np.float32)


def _softmax_rows(value: np.ndarray) -> np.ndarray:
    shifted = value - np.max(value, axis=1, keepdims=True)
    exponential = np.exp(shifted)
    return exponential / np.maximum(
        np.sum(exponential, axis=1, keepdims=True), 1e-30
    )


def _vector_to_distributions(
    vector: np.ndarray,
    num_delays: int,
) -> tuple[np.ndarray, np.ndarray]:
    value = np.asarray(vector, dtype=np.float64)
    pas = _softmax_rows(value[:, : M_V * M_H])
    pdp = _softmax_rows(value[:, M_V * M_H :])
    if pdp.shape[1] != num_delays:
        raise ValueError("spectral vector delay dimension differs")
    return pas.astype(np.float32), pdp.astype(np.float32)


def _derive_true_spectral_vectors(
    *,
    rows: np.ndarray,
    batch_size: int,
    channels: np.ndarray,
    original_indices: np.ndarray,
    delay_indices: np.ndarray,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for start in range(0, len(rows), batch_size):
        stop = min(len(rows), start + batch_size)
        target = _true_channels(
            channels, original_indices, rows[start:stop]
        )
        pas, pdp = _channel_spectral_distributions(
            target, delay_indices
        )
        chunks.append(_distributions_to_vector(pas, pdp))
        print(
            f"derive v17 absolute spectra {stop}/{len(rows)}",
            flush=True,
        )
    result = np.concatenate(chunks, axis=0)
    if not np.isfinite(result).all():
        raise ValueError("absolute spectral vectors contain NaN or Inf")
    return result


def _fit_pca(
    vector: np.ndarray,
    *,
    max_rank: int,
) -> dict[str, np.ndarray]:
    value = np.asarray(vector, dtype=np.float64)
    mean = np.mean(value, axis=0, dtype=np.float64)
    std = np.std(value, axis=0, dtype=np.float64)
    std[std < 1e-6] = 1.0
    normalized = (value - mean) / std
    _, singular, vh = np.linalg.svd(normalized, full_matrices=False)
    rank = min(max_rank, len(vh))
    total = float(np.sum(singular**2))
    explained = np.cumsum(singular[:rank] ** 2) / max(total, 1e-30)
    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "components": vh[:rank].astype(np.float32),
        "explained_ratio": explained.astype(np.float64),
    }


def _pca_transform(
    vector: np.ndarray,
    pca: dict[str, np.ndarray],
    rank: int,
) -> np.ndarray:
    normalized = (
        np.asarray(vector, dtype=np.float32) - pca["mean"]
    ) / pca["std"]
    return (
        normalized @ np.asarray(pca["components"][:rank]).T
    ).astype(np.float32)


def _pca_inverse(
    coefficient: np.ndarray,
    pca: dict[str, np.ndarray],
    rank: int,
) -> np.ndarray:
    normalized = (
        np.asarray(coefficient, dtype=np.float32)
        @ np.asarray(pca["components"][:rank])
    )
    return (normalized * pca["std"] + pca["mean"]).astype(
        np.float32
    )


def _cosine_mean(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    numerator = np.sum(x * y, axis=1, dtype=np.float64)
    denominator = np.sqrt(
        np.sum(x * x, axis=1, dtype=np.float64)
        * np.sum(y * y, axis=1, dtype=np.float64)
    )
    cosine = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0.0,
    )
    return float(np.mean(cosine))


def _rank_diagnostics(
    pca: dict[str, np.ndarray],
    validation_vectors: np.ndarray,
    delay_count: int,
) -> tuple[int, bool, list[dict[str, Any]]]:
    target_pas, target_pdp = _vector_to_distributions(
        validation_vectors, delay_count
    )
    trials: list[dict[str, Any]] = []
    for rank in RANK_CANDIDATES:
        if rank > len(pca["components"]):
            continue
        coefficient = _pca_transform(validation_vectors, pca, rank)
        reconstructed = _pca_inverse(coefficient, pca, rank)
        pas, pdp = _vector_to_distributions(
            reconstructed, delay_count
        )
        trials.append(
            {
                "rank": rank,
                "PAS_distribution_cosine": _cosine_mean(
                    target_pas, pas
                ),
                "PDP_distribution_cosine": _cosine_mean(
                    target_pdp, pdp
                ),
                "explained_training_variance_ratio": float(
                    pca["explained_ratio"][rank - 1]
                ),
            }
        )
    passing = [
        trial
        for trial in trials
        if trial["PAS_distribution_cosine"] >= PCA_COSINE_GATE
        and trial["PDP_distribution_cosine"] >= PCA_COSINE_GATE
    ]
    if passing:
        selected = min(passing, key=lambda item: int(item["rank"]))
        return int(selected["rank"]), True, trials
    selected = max(
        trials,
        key=lambda item: float(item["PAS_distribution_cosine"])
        + float(item["PDP_distribution_cosine"]),
    )
    return int(selected["rank"]), False, trials


def _position_map_features(
    positions: np.ndarray,
    rows: np.ndarray,
    bs_position: np.ndarray,
) -> np.ndarray:
    raw = raw_position_features(positions[rows], bs_position)
    delta = (
        np.asarray(positions[rows], dtype=np.float32)
        - np.asarray(bs_position, dtype=np.float32).reshape(1, 3)
    )
    quadratic = np.stack(
        [
            delta[:, 0] ** 2,
            delta[:, 1] ** 2,
            delta[:, 2] ** 2,
            delta[:, 0] * delta[:, 1],
            delta[:, 0] * delta[:, 2],
            delta[:, 1] * delta[:, 2],
        ],
        axis=1,
    )
    return np.concatenate([raw, quadratic], axis=1).astype(np.float32)


def _map_features(
    positions: np.ndarray,
    rows: np.ndarray,
    bs_position: np.ndarray,
    pointcloud: np.ndarray,
    *,
    include_pointcloud: bool,
    point_permutation: np.ndarray | None,
) -> np.ndarray:
    position = _position_map_features(positions, rows, bs_position)
    if not include_pointcloud:
        return position
    point = np.asarray(
        pointcloud[rows][:, POINTCLOUD_COLUMNS], dtype=np.float32
    )
    if point_permutation is not None:
        point = point[np.asarray(point_permutation, dtype=np.int64)]
    value = np.concatenate([position, point], axis=1).astype(np.float32)
    if not np.isfinite(value).all():
        raise ValueError("spectral map features contain NaN or Inf")
    return value


def _fit_multioutput_ridge(
    features: np.ndarray,
    target: np.ndarray,
    alpha: float,
) -> dict[str, np.ndarray | float]:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    mean = np.mean(x, axis=0, dtype=np.float64)
    std = np.std(x, axis=0, dtype=np.float64)
    std[std < 1e-8] = 1.0
    normalized = (x - mean) / std
    design = np.concatenate(
        [np.ones((len(x), 1)), normalized], axis=1
    )
    gram = design.T @ design
    penalty = np.eye(design.shape[1], dtype=np.float64) * alpha
    penalty[0, 0] = 0.0
    rhs = design.T @ y
    try:
        coefficient = np.linalg.solve(gram + penalty, rhs)
    except np.linalg.LinAlgError:
        coefficient = np.linalg.lstsq(
            gram + penalty, rhs, rcond=None
        )[0]
    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "intercept": coefficient[0].astype(np.float32),
        "coefficient": coefficient[1:].astype(np.float32),
        "alpha": float(alpha),
    }


def _predict_multioutput_ridge(
    model: dict[str, np.ndarray | float],
    features: np.ndarray,
) -> np.ndarray:
    normalized = (
        np.asarray(features, dtype=np.float32)
        - np.asarray(model["mean"], dtype=np.float32)
    ) / np.asarray(model["std"], dtype=np.float32)
    return (
        np.asarray(model["intercept"], dtype=np.float32)
        + normalized
        @ np.asarray(model["coefficient"], dtype=np.float32)
    ).astype(np.float32)


def _select_ridge_model(
    fit_features: np.ndarray,
    fit_target: np.ndarray,
    validation_features: np.ndarray,
    validation_target: np.ndarray,
) -> tuple[dict[str, np.ndarray | float], list[dict[str, float]]]:
    best_model: dict[str, np.ndarray | float] | None = None
    best_mse = float("inf")
    trials: list[dict[str, float]] = []
    for alpha in RIDGE_ALPHA_CANDIDATES:
        model = _fit_multioutput_ridge(
            fit_features, fit_target, alpha
        )
        prediction = _predict_multioutput_ridge(
            model, validation_features
        )
        mse = float(
            np.mean(
                (
                    np.asarray(prediction, dtype=np.float64)
                    - np.asarray(validation_target, dtype=np.float64)
                )
                ** 2
            )
        )
        trials.append(
            {"alpha": float(alpha), "coefficient_MSE": mse}
        )
        if mse < best_mse:
            best_mse = mse
            best_model = model
    assert best_model is not None
    return best_model, trials


def _masks_from_distributions(
    prediction: np.ndarray,
    target_pas: np.ndarray,
    target_pdp: np.ndarray,
    delay_indices: np.ndarray,
    strength: float,
) -> tuple[np.ndarray, np.ndarray]:
    current_pas, current_pdp = _channel_spectral_distributions(
        prediction, delay_indices
    )
    pas_ratio = np.sqrt(
        np.maximum(target_pas, 1e-30)
        / np.maximum(current_pas, 1e-30)
    )
    pdp_ratio = np.sqrt(
        np.maximum(target_pdp, 1e-30)
        / np.maximum(current_pdp, 1e-30)
    )
    pas_bounded = np.clip(pas_ratio, *MASK_BOUNDS)
    pdp_bounded = np.clip(pdp_ratio, *MASK_BOUNDS)
    pas_mask = np.exp(
        strength * np.log(np.maximum(pas_bounded, 1e-30))
    )
    pdp_mask = np.exp(
        strength * np.log(np.maximum(pdp_bounded, 1e-30))
    )
    return pas_mask.astype(np.float32), pdp_mask.astype(np.float32)


def _apply_spectral_map(
    prediction: np.ndarray,
    target_pas: np.ndarray,
    target_pdp: np.ndarray,
    delay_indices: np.ndarray,
    strength: float,
) -> np.ndarray:
    if strength == 0.0:
        return prediction
    pas_mask, pdp_mask = _masks_from_distributions(
        prediction,
        target_pas,
        target_pdp,
        delay_indices,
        strength,
    )
    angle_corrected = _apply_descriptor(
        "shared-angle-shape",
        prediction,
        pas_mask,
        delay_indices,
    )
    return _apply_descriptor(
        "shared-delay-shape",
        angle_corrected,
        pdp_mask,
        delay_indices,
    )


def _predicted_distributions(
    coefficient: np.ndarray,
    pca: dict[str, np.ndarray],
    rank: int,
    delay_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    vector = _pca_inverse(coefficient, pca, rank)
    return _vector_to_distributions(vector, delay_count)


def _evaluate_strength_grid(
    *,
    rows: np.ndarray,
    batch_size: int,
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    base_targets: np.ndarray,
    base_power: np.ndarray,
    delay_indices: np.ndarray,
    phase: np.ndarray,
    scale: np.ndarray,
    channels: np.ndarray,
    original_indices: np.ndarray,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    baseline_metrics = StreamingCompetitionMetrics()
    candidates = {
        (method, strength): StreamingCompetitionMetrics()
        for method in METHODS
        for strength in STRENGTH_CANDIDATES
        if strength > 0.0
    }
    for start in range(0, len(rows), batch_size):
        stop = min(len(rows), start + batch_size)
        query = rows[start:stop]
        prediction = _v10_predictions(
            query,
            base_targets,
            base_power,
            delay_indices,
            phase[start:stop],
            scale[start:stop],
        )
        target = _true_channels(channels, original_indices, query)
        baseline_metrics.update(target, prediction)
        for method in METHODS:
            pas, pdp = predictions[method]
            for strength in STRENGTH_CANDIDATES:
                if strength == 0.0:
                    continue
                corrected = _apply_spectral_map(
                    prediction,
                    pas[start:stop],
                    pdp[start:stop],
                    delay_indices,
                    strength,
                )
                candidates[(method, strength)].update(
                    target, corrected
                )
        print(
            f"select v17 spectral strength {stop}/{len(rows)}",
            flush=True,
        )
    baseline = baseline_metrics.compute()
    selections: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        history = [
            {"strength": 0.0, **baseline, "eligible": True}
        ]
        best_strength = 0.0
        best_metrics = baseline
        for strength in STRENGTH_CANDIDATES:
            if strength == 0.0:
                continue
            metrics = candidates[(method, strength)].compute()
            eligible = (
                float(metrics["C1_PAS_cosine"])
                >= float(baseline["C1_PAS_cosine"]) - 0.001
                and float(metrics["C2_PDP_cosine"])
                >= float(baseline["C2_PDP_cosine"]) - 0.001
                and float(metrics["C3_global_NMSE"])
                <= float(baseline["C3_global_NMSE"]) + 0.01
                and float(metrics["position_NMSE_q90"])
                <= float(baseline["position_NMSE_q90"]) * 1.02
            )
            history.append(
                {
                    "strength": strength,
                    **metrics,
                    "eligible": eligible,
                }
            )
            if eligible and float(metrics["composite_score"]) > (
                float(best_metrics["composite_score"]) + 1e-7
            ):
                best_strength = strength
                best_metrics = metrics
        selections[method] = {
            "selected_strength": best_strength,
            "inner_validation_identity": baseline,
            "inner_validation_selected": best_metrics,
            "history": history,
        }
    return baseline, selections


def _model_key(method: str, field: str) -> str:
    return f"{method.replace('-', '_')}__{field}"


def fit_absolute_spectral_map(
    work_dir: Path,
    *,
    seed: int,
    inner_validation_fraction: float,
    batch_size: int,
    max_train_samples: int,
) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    if not 0.0 < inner_validation_fraction < 1.0:
        raise ValueError("inner_validation_fraction must be in (0, 1)")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    for filename in (CHECKPOINT_FILENAME, CALIBRATION_FILENAME):
        if (work_dir / filename).exists():
            raise FileExistsError(
                f"refusing to overwrite {work_dir / filename}"
            )
    manifest, split, positions, _, _, delay_indices = _training_arrays(
        work_dir
    )
    all_train_rows = np.asarray(split["train_indices"], dtype=np.int64)
    outer_validation_rows = np.asarray(
        split["val_indices"], dtype=np.int64
    )
    if max_train_samples > 0:
        if max_train_samples < 16 or max_train_samples > len(all_train_rows):
            raise ValueError(
                "max_train_samples must be 0 or between 16 and train size"
            )
        train_rows = np.sort(
            np.random.default_rng(seed).choice(
                all_train_rows, size=max_train_samples, replace=False
            )
        )
    else:
        train_rows = all_train_rows
    order = np.random.default_rng(seed).permutation(train_rows)
    inner_count = max(
        4, int(round(len(train_rows) * inner_validation_fraction))
    )
    if inner_count >= len(train_rows):
        raise ValueError("inner validation split leaves no fitting positions")
    inner_validation_rows = np.sort(order[:inner_count])
    inner_fit_rows = np.sort(order[inner_count:])
    row_lookup = np.full(len(positions), -1, dtype=np.int64)
    row_lookup[train_rows] = np.arange(len(train_rows))
    inner_fit_offsets = row_lookup[inner_fit_rows]
    inner_validation_offsets = row_lookup[inner_validation_rows]
    if np.any(inner_fit_offsets < 0) or np.any(
        inner_validation_offsets < 0
    ):
        raise RuntimeError("inner split lookup failed")

    source = _required_source_paths(Path(manifest["project_root"]))
    channels = np.load(
        source["train_channel"], mmap_mode="r", allow_pickle=False
    )
    original_indices = np.asarray(split["original_indices"], dtype=np.int64)
    started = time.time()
    vectors = _derive_true_spectral_vectors(
        rows=train_rows,
        batch_size=batch_size,
        channels=channels,
        original_indices=original_indices,
        delay_indices=delay_indices,
    )
    inner_pca = _fit_pca(
        vectors[inner_fit_offsets], max_rank=max(RANK_CANDIDATES)
    )
    selected_rank, pca_gate, rank_trials = _rank_diagnostics(
        inner_pca,
        vectors[inner_validation_offsets],
        len(delay_indices),
    )
    fit_coefficients = _pca_transform(
        vectors[inner_fit_offsets], inner_pca, selected_rank
    )
    validation_coefficients = _pca_transform(
        vectors[inner_validation_offsets],
        inner_pca,
        selected_rank,
    )
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    pointcloud = np.load(
        work_dir / POINTCLOUD_FEATURE_FILENAME, allow_pickle=False
    )["features"]
    inner_permutation = np.random.default_rng(seed + 1).permutation(
        len(train_rows)
    )
    feature_sets: dict[str, np.ndarray] = {
        "position-map": _map_features(
            positions,
            train_rows,
            bs_position,
            pointcloud,
            include_pointcloud=False,
            point_permutation=None,
        ),
        "pointcloud-map": _map_features(
            positions,
            train_rows,
            bs_position,
            pointcloud,
            include_pointcloud=True,
            point_permutation=None,
        ),
        "pointcloud-map-shuffled": _map_features(
            positions,
            train_rows,
            bs_position,
            pointcloud,
            include_pointcloud=True,
            point_permutation=inner_permutation,
        ),
    }
    inner_models: dict[str, dict[str, np.ndarray | float]] = {}
    ridge_trials: dict[str, list[dict[str, float]]] = {}
    validation_coefficient_predictions = {
        "mean-map": np.zeros_like(validation_coefficients)
    }
    for method in METHODS:
        if method == "mean-map":
            continue
        features = feature_sets[method]
        model, trials = _select_ridge_model(
            features[inner_fit_offsets],
            fit_coefficients,
            features[inner_validation_offsets],
            validation_coefficients,
        )
        inner_models[method] = model
        ridge_trials[method] = trials
        validation_coefficient_predictions[method] = (
            _predict_multioutput_ridge(
                model, features[inner_validation_offsets]
            )
        )
    validation_spectra = {
        method: _predicted_distributions(
            coefficient,
            inner_pca,
            selected_rank,
            len(delay_indices),
        )
        for method, coefficient in validation_coefficient_predictions.items()
    }
    train_phase, train_scale, _ = _v10_phase_scale(
        work_dir,
        positions,
        all_train_rows,
        train_rows,
        bs_position,
        exclude_same_index=True,
    )
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_power = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )
    inner_baseline, selections = _evaluate_strength_grid(
        rows=inner_validation_rows,
        batch_size=batch_size,
        predictions=validation_spectra,
        base_targets=base_targets,
        base_power=base_power,
        delay_indices=delay_indices,
        phase=train_phase[inner_validation_offsets],
        scale=train_scale[inner_validation_offsets],
        channels=channels,
        original_indices=original_indices,
    )

    full_pca = _fit_pca(vectors, max_rank=selected_rank)
    full_coefficients = _pca_transform(
        vectors, full_pca, selected_rank
    )
    full_permutation = np.random.default_rng(seed + 2).permutation(
        len(train_rows)
    )
    full_features = {
        "position-map": feature_sets["position-map"],
        "pointcloud-map": feature_sets["pointcloud-map"],
        "pointcloud-map-shuffled": _map_features(
            positions,
            train_rows,
            bs_position,
            pointcloud,
            include_pointcloud=True,
            point_permutation=full_permutation,
        ),
    }
    full_models = {}
    for method in METHODS:
        if method == "mean-map":
            continue
        selected_alpha = float(inner_models[method]["alpha"])
        full_models[method] = _fit_multioutput_ridge(
            full_features[method],
            full_coefficients,
            selected_alpha,
        )
    checkpoint: dict[str, np.ndarray] = {
        "train_indices": train_rows,
        "outer_validation_indices": outer_validation_rows,
        "pca_mean": full_pca["mean"],
        "pca_std": full_pca["std"],
        "pca_components": full_pca["components"],
        "selected_rank": np.asarray(selected_rank, dtype=np.int64),
        "validation_permutation_seed": np.asarray(
            seed + 3, dtype=np.int64
        ),
    }
    for method, model in full_models.items():
        for field in ("mean", "std", "intercept", "coefficient"):
            checkpoint[_model_key(method, field)] = np.asarray(
                model[field]
            )
        checkpoint[_model_key(method, "alpha")] = np.asarray(
            model["alpha"], dtype=np.float64
        )
    np.savez_compressed(work_dir / CHECKPOINT_FILENAME, **checkpoint)
    result = {
        "completed_at": utc_now(),
        "work_dir": str(work_dir),
        "environment": manifest.get("environment"),
        "fit_scope": "PCA, rank, ridge penalties, models, and strengths use outer-training positions only",
        "outer_validation_target_usage": "none",
        "train_samples_available": int(len(all_train_rows)),
        "train_samples_used": int(len(train_rows)),
        "inner_fit_samples": int(len(inner_fit_rows)),
        "inner_validation_samples": int(len(inner_validation_rows)),
        "seed": seed,
        "selected_rank": selected_rank,
        "pca_reconstruction_gate_passed": pca_gate,
        "pca_cosine_gate": PCA_COSINE_GATE,
        "rank_trials": rank_trials,
        "ridge_alpha_candidates": list(RIDGE_ALPHA_CANDIDATES),
        "ridge_trials": ridge_trials,
        "selected_ridge_alphas": {
            method: float(model["alpha"])
            for method, model in inner_models.items()
        },
        "strength_candidates": list(STRENGTH_CANDIDATES),
        "mask_bounds": list(MASK_BOUNDS),
        "application_order": [
            "shared energy-neutral angle mask",
            "shared energy-neutral retained-delay mask",
        ],
        "inner_validation_identity": inner_baseline,
        "methods": selections,
        "inner_permutation_seed": seed + 1,
        "full_permutation_seed": seed + 2,
        "validation_permutation_seed": seed + 3,
        "elapsed_seconds": time.time() - started,
        "checkpoint": str(work_dir / CHECKPOINT_FILENAME),
        "evidence_level": "exploratory_post_hoc_single_outer_split",
        "known_limitation": "shared PAS/PDP marginals discard UE and antenna-specific structure",
    }
    save_json(work_dir / CALIBRATION_FILENAME, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _load_ridge_model(
    checkpoint: Any,
    method: str,
) -> dict[str, np.ndarray | float]:
    return {
        "mean": np.asarray(checkpoint[_model_key(method, "mean")]),
        "std": np.asarray(checkpoint[_model_key(method, "std")]),
        "intercept": np.asarray(
            checkpoint[_model_key(method, "intercept")]
        ),
        "coefficient": np.asarray(
            checkpoint[_model_key(method, "coefficient")]
        ),
        "alpha": float(checkpoint[_model_key(method, "alpha")]),
    }


def evaluate_absolute_spectral_map(
    work_dir: Path,
    *,
    batch_size: int,
    limit: int,
) -> dict[str, dict[str, Any]]:
    work_dir = work_dir.resolve()
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    manifest, split, positions, _, _, delay_indices = _training_arrays(
        work_dir
    )
    train_rows = np.asarray(split["train_indices"], dtype=np.int64)
    full_validation_rows = np.asarray(
        split["val_indices"], dtype=np.int64
    )
    validation_rows = (
        full_validation_rows[:limit] if limit > 0 else full_validation_rows
    )
    formal = limit == 0
    method_names = ("v10-reference", *METHODS)
    if formal:
        outputs = [
            work_dir / f"metrics_absolute-spectral-map-v17-{method}.json"
            for method in method_names
        ]
        existing = [str(path) for path in outputs if path.exists()]
        if existing:
            raise FileExistsError(f"refusing to overwrite {existing}")
    calibration = json.loads(
        (work_dir / CALIBRATION_FILENAME).read_text(encoding="utf-8")
    )
    checkpoint = np.load(
        work_dir / CHECKPOINT_FILENAME, allow_pickle=False
    )
    if not np.array_equal(
        full_validation_rows,
        np.asarray(
            checkpoint["outer_validation_indices"], dtype=np.int64
        ),
    ):
        raise RuntimeError("v17 checkpoint does not match validation split")
    rank = int(checkpoint["selected_rank"])
    pca = {
        "mean": np.asarray(checkpoint["pca_mean"]),
        "std": np.asarray(checkpoint["pca_std"]),
        "components": np.asarray(checkpoint["pca_components"]),
    }
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    pointcloud = np.load(
        work_dir / POINTCLOUD_FEATURE_FILENAME, allow_pickle=False
    )["features"]
    validation_permutation = np.random.default_rng(
        int(checkpoint["validation_permutation_seed"])
    ).permutation(len(validation_rows))
    feature_sets = {
        "position-map": _map_features(
            positions,
            validation_rows,
            bs_position,
            pointcloud,
            include_pointcloud=False,
            point_permutation=None,
        ),
        "pointcloud-map": _map_features(
            positions,
            validation_rows,
            bs_position,
            pointcloud,
            include_pointcloud=True,
            point_permutation=None,
        ),
        "pointcloud-map-shuffled": _map_features(
            positions,
            validation_rows,
            bs_position,
            pointcloud,
            include_pointcloud=True,
            point_permutation=validation_permutation,
        ),
    }
    coefficient_predictions = {
        "mean-map": np.zeros(
            (len(validation_rows), rank), dtype=np.float32
        )
    }
    for method in METHODS:
        if method == "mean-map":
            continue
        model = _load_ridge_model(checkpoint, method)
        coefficient_predictions[method] = _predict_multioutput_ridge(
            model, feature_sets[method]
        )
    predicted_spectra = {
        method: _predicted_distributions(
            coefficient, pca, rank, len(delay_indices)
        )
        for method, coefficient in coefficient_predictions.items()
    }
    strengths = {
        method: float(
            calibration["methods"][method]["selected_strength"]
        )
        for method in METHODS
    }
    phase, scale, _ = _v10_phase_scale(
        work_dir,
        positions,
        train_rows,
        validation_rows,
        bs_position,
        exclude_same_index=False,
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
    metrics = {
        method: StreamingCompetitionMetrics() for method in method_names
    }
    started = time.time()
    for start in range(0, len(validation_rows), batch_size):
        stop = min(len(validation_rows), start + batch_size)
        rows = validation_rows[start:stop]
        prediction = _v10_predictions(
            rows,
            base_targets,
            base_power,
            delay_indices,
            phase[start:stop],
            scale[start:stop],
        )
        target = _true_channels(channels, original_indices, rows)
        metrics["v10-reference"].update(target, prediction)
        for method in METHODS:
            pas, pdp = predicted_spectra[method]
            corrected = _apply_spectral_map(
                prediction,
                pas[start:stop],
                pdp[start:stop],
                delay_indices,
                strengths[method],
            )
            metrics[method].update(target, corrected)
        print(
            f"evaluate v17 {stop}/{len(validation_rows)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    results: dict[str, dict[str, Any]] = {}
    for method in method_names:
        result = metrics[method].compute()
        result.update(
            {
                "method": f"absolute-spectral-map-v17-{method}",
                "completed_at": utc_now(),
                "validation_indices_count": int(len(validation_rows)),
                "selected_rank": rank,
                "selected_strength": (
                    0.0
                    if method == "v10-reference"
                    else strengths[method]
                ),
                "outer_validation_target_usage": "evaluation only; never used for fitting or selection",
                "evidence_level": "exploratory_post_hoc_single_outer_split",
                "elapsed_seconds": time.time() - started,
            }
        )
        if formal:
            save_json(
                work_dir
                / f"metrics_absolute-spectral-map-v17-{method}.json",
                result,
            )
        results[method] = result
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def _general_checks(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, bool]:
    pas_gain = float(candidate["C1_PAS_cosine"]) - float(
        baseline["C1_PAS_cosine"]
    )
    pdp_gain = float(candidate["C2_PDP_cosine"]) - float(
        baseline["C2_PDP_cosine"]
    )
    return {
        "selected_nonzero_strength": float(
            candidate["selected_strength"]
        )
        > 0.0,
        "composite_gain_at_least_0p001": float(
            candidate["composite_score"]
        )
        >= float(baseline["composite_score"]) + 0.001,
        "combined_pas_pdp_gain_at_least_0p002": pas_gain + pdp_gain
        >= 0.002,
        "pas_no_more_than_0p001_worse": pas_gain >= -0.001,
        "pdp_no_more_than_0p001_worse": pdp_gain >= -0.001,
        "global_nmse_no_more_than_0p01_worse": float(
            candidate["C3_global_NMSE"]
        )
        <= float(baseline["C3_global_NMSE"]) + 0.01,
        "q90_no_more_than_2_percent_worse": float(
            candidate["position_NMSE_q90"]
        )
        <= float(baseline["position_NMSE_q90"]) * 1.02,
    }


def report_absolute_spectral_map(work_dir: Path) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    output = work_dir / REPORT_FILENAME
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    metrics = {}
    for method in ("v10-reference", *METHODS):
        path = (
            work_dir
            / f"metrics_absolute-spectral-map-v17-{method}.json"
        )
        if not path.exists():
            raise FileNotFoundError(path)
        metrics[method] = json.loads(path.read_text(encoding="utf-8"))
    calibration = json.loads(
        (work_dir / CALIBRATION_FILENAME).read_text(encoding="utf-8")
    )
    baseline = metrics["v10-reference"]
    mean_candidate = metrics["mean-map"]
    position_candidate = metrics["position-map"]
    point_candidate = metrics["pointcloud-map"]
    shuffled_candidate = metrics["pointcloud-map-shuffled"]
    pca_gate = bool(calibration["pca_reconstruction_gate_passed"])
    mean_checks = {
        "pca_reconstruction_gate_passed": pca_gate,
        **_general_checks(mean_candidate, baseline),
    }
    position_checks = {
        "pca_reconstruction_gate_passed": pca_gate,
        **_general_checks(position_candidate, baseline),
        "beats_mean_by_0p0003": float(
            position_candidate["composite_score"]
        )
        >= float(mean_candidate["composite_score"]) + 0.0003,
    }
    point_checks = {
        "pca_reconstruction_gate_passed": pca_gate,
        **_general_checks(point_candidate, baseline),
        "beats_position_by_0p0003": float(
            point_candidate["composite_score"]
        )
        >= float(position_candidate["composite_score"]) + 0.0003,
        "beats_shuffled_by_0p0003": float(
            point_candidate["composite_score"]
        )
        >= float(shuffled_candidate["composite_score"]) + 0.0003,
    }
    if all(point_checks.values()):
        decision = "retain_pointcloud_spectral_map"
    elif all(position_checks.values()):
        decision = "retain_position_spectral_map"
    elif all(mean_checks.values()):
        decision = "retain_mean_spectral_map"
    else:
        decision = "stop_shared_absolute_spectral_map"
    report = {
        "completed_at": utc_now(),
        "decision": decision,
        "pointcloud_predeclared_checks": point_checks,
        "position_fallback_checks": position_checks,
        "mean_fallback_checks": mean_checks,
        "selected_rank": calibration["selected_rank"],
        "rank_trials": calibration["rank_trials"],
        "selected_ridge_alphas": calibration[
            "selected_ridge_alphas"
        ],
        "selected_strengths": {
            method: calibration["methods"][method][
                "selected_strength"
            ]
            for method in METHODS
        },
        "metrics": metrics,
        "evidence_level": "exploratory_post_hoc_single_outer_split",
    }
    save_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report
