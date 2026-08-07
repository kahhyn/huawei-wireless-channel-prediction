from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .bounded_pas_predictor_pipeline import _v10_phase_scale
from .global_phase_pipeline import _fit_radial_phase
from .headroom_attribution_pipeline import (
    _apply_descriptor,
    _delay_groups,
    _optimal_complex_coefficient,
    _true_channels,
    _v10_predictions,
)
from .local_neural import nearest_training_neighbours
from .local_pipeline import _training_arrays
from .metrics import StreamingCompetitionMetrics
from .pipeline import _required_source_paths, save_json, utc_now
from .robust_map_pipeline import BASE_POWER_FILENAME, BASE_TARGET_FILENAME
from .transforms import channel_to_grid_np


TARGET_FILENAME = "delay4_shrinkage_v15.npz"
CALIBRATION_FILENAME = "delay4_shrinkage_v15.json"
REPORT_FILENAME = "delay4_shrinkage_v15_report.json"
METHODS = (
    "global-raw",
    "global-transport",
    "global-transport-shuffled",
    "delay4-raw",
    "delay4-transport",
    "delay4-transport-shuffled",
)
ALPHA_CANDIDATES = (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0)


def _blend_complex_identity(
    descriptor: np.ndarray, alpha: float
) -> np.ndarray:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    value = np.asarray(descriptor, dtype=np.complex128)
    magnitude = np.maximum(np.abs(value), 1e-12)
    phase = np.angle(value)
    blended = np.exp(alpha * np.log(magnitude) + 1j * alpha * phase)
    return blended.astype(np.complex64)


def _transport_complex_descriptor(
    descriptor: np.ndarray,
    query_range: np.ndarray,
    source_range: np.ndarray,
    radial_k: np.ndarray,
) -> np.ndarray:
    value = np.asarray(descriptor, dtype=np.complex64)
    k = np.asarray(radial_k, dtype=np.float64).reshape(1, -1)
    delta = (
        np.asarray(query_range, dtype=np.float64)
        - np.asarray(source_range, dtype=np.float64)
    ).reshape(-1, 1)
    if value.ndim != 2 or value.shape[1] != k.shape[1]:
        raise ValueError("descriptor and radial_k dimensions differ")
    return (value * np.exp(1j * delta * k)).astype(np.complex64)


def _derive_complex_descriptors(
    *,
    rows: np.ndarray,
    batch_size: int,
    base_targets: np.ndarray,
    base_power: np.ndarray,
    delay_indices: np.ndarray,
    phase: np.ndarray,
    scale: np.ndarray,
    channels: np.ndarray,
    original_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    global_values: list[np.ndarray] = []
    delay4_values: list[np.ndarray] = []
    global_importance: list[np.ndarray] = []
    delay4_importance: list[np.ndarray] = []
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
        batch = len(query)
        global_value = _optimal_complex_coefficient(
            prediction, target, reduce_axes=(1, 2, 3)
        ).reshape(batch, 1)
        global_weight = np.sum(
            np.abs(prediction) ** 2,
            axis=(1, 2, 3),
            dtype=np.float64,
        )[:, None]

        pred_delay = np.fft.ifft(
            channel_to_grid_np(prediction), axis=-1, norm="ortho"
        )
        target_delay = np.fft.ifft(
            channel_to_grid_np(target), axis=-1, norm="ortho"
        )
        delay_value = np.empty((batch, 4), dtype=np.complex64)
        delay_weight = np.empty((batch, 4), dtype=np.float64)
        for group_index, indices in enumerate(_delay_groups(delay_indices)):
            delay_value[:, group_index] = _optimal_complex_coefficient(
                pred_delay[..., indices],
                target_delay[..., indices],
                reduce_axes=(1, 2, 3, 4, 5),
            ).reshape(batch)
            delay_weight[:, group_index] = np.sum(
                np.abs(pred_delay[..., indices]) ** 2,
                axis=(1, 2, 3, 4, 5),
                dtype=np.float64,
            )
        global_values.append(global_value)
        delay4_values.append(delay_value)
        global_importance.append(global_weight)
        delay4_importance.append(delay_weight)
        print(
            f"derive v15 correction targets {stop}/{len(rows)}",
            flush=True,
        )
    return (
        np.concatenate(global_values, axis=0),
        np.concatenate(delay4_values, axis=0),
        np.concatenate(global_importance, axis=0),
        np.concatenate(delay4_importance, axis=0),
    )


def _fit_transport(
    ranges: np.ndarray,
    descriptors: np.ndarray,
    importance: np.ndarray,
    *,
    k_max: float,
    k_step: float,
) -> dict[str, np.ndarray]:
    values = np.asarray(descriptors, dtype=np.complex64)
    weights = np.asarray(importance, dtype=np.float64)
    ranges = np.asarray(ranges, dtype=np.float64)
    radial_k = np.empty(values.shape[1], dtype=np.float64)
    radial_bias = np.empty(values.shape[1], dtype=np.complex64)
    resultant = np.empty(values.shape[1], dtype=np.float64)
    for group in range(values.shape[1]):
        magnitude = np.abs(values[:, group])
        phase = np.divide(
            values[:, group],
            magnitude,
            out=np.ones(len(values), dtype=np.complex64),
            where=magnitude > 1e-12,
        )
        k, bias, score = _fit_radial_phase(
            ranges,
            phase,
            weights[:, group],
            k_max=k_max,
            k_step=k_step,
        )
        radial_k[group] = k
        radial_bias[group] = bias
        resultant[group] = score
    return {
        "radial_k": radial_k,
        "radial_bias": radial_bias,
        "resultant": resultant,
    }


def _descriptor_predictions(
    *,
    positions: np.ndarray,
    query_rows: np.ndarray,
    candidate_rows: np.ndarray,
    all_descriptor_rows: np.ndarray,
    global_descriptors: np.ndarray,
    delay4_descriptors: np.ndarray,
    global_k: np.ndarray,
    delay4_k: np.ndarray,
    bs_position: np.ndarray,
    permutation_seed: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    neighbours, distances = nearest_training_neighbours(
        positions,
        query_rows,
        candidate_rows,
        1,
        exclude_same_index=False,
    )
    full_lookup = np.full(len(positions), -1, dtype=np.int64)
    full_lookup[all_descriptor_rows] = np.arange(len(all_descriptor_rows))
    candidate_lookup = np.full(len(positions), -1, dtype=np.int64)
    candidate_lookup[candidate_rows] = np.arange(len(candidate_rows))
    source_full_offsets = full_lookup[neighbours[:, 0]]
    source_candidate_offsets = candidate_lookup[neighbours[:, 0]]
    if np.any(source_full_offsets < 0) or np.any(source_candidate_offsets < 0):
        raise RuntimeError("nearest descriptor source lookup failed")
    candidate_full_offsets = full_lookup[candidate_rows]
    permutation = np.random.default_rng(permutation_seed).permutation(
        len(candidate_rows)
    )
    shuffled_full_offsets = candidate_full_offsets[
        permutation[source_candidate_offsets]
    ]
    ranges = np.linalg.norm(
        np.asarray(positions, dtype=np.float64)
        - np.asarray(bs_position, dtype=np.float64).reshape(1, 3),
        axis=1,
    )
    query_range = ranges[query_rows]
    source_range = ranges[all_descriptor_rows[source_full_offsets]]
    shuffled_source_range = ranges[
        all_descriptor_rows[shuffled_full_offsets]
    ]

    global_raw = global_descriptors[source_full_offsets]
    delay4_raw = delay4_descriptors[source_full_offsets]
    global_shuffled = global_descriptors[shuffled_full_offsets]
    delay4_shuffled = delay4_descriptors[shuffled_full_offsets]
    predictions = {
        "global-raw": global_raw,
        "global-transport": _transport_complex_descriptor(
            global_raw, query_range, source_range, global_k
        ),
        "global-transport-shuffled": _transport_complex_descriptor(
            global_shuffled,
            query_range,
            shuffled_source_range,
            global_k,
        ),
        "delay4-raw": delay4_raw,
        "delay4-transport": _transport_complex_descriptor(
            delay4_raw, query_range, source_range, delay4_k
        ),
        "delay4-transport-shuffled": _transport_complex_descriptor(
            delay4_shuffled,
            query_range,
            shuffled_source_range,
            delay4_k,
        ),
    }
    return predictions, distances[:, 0]


def _evaluate_alpha_grid(
    *,
    rows: np.ndarray,
    batch_size: int,
    method_descriptors: dict[str, np.ndarray],
    base_targets: np.ndarray,
    base_power: np.ndarray,
    delay_indices: np.ndarray,
    phase: np.ndarray,
    scale: np.ndarray,
    channels: np.ndarray,
    original_indices: np.ndarray,
    nmse_tolerance: float,
    q90_ratio_ceiling: float,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    baseline_metrics = StreamingCompetitionMetrics()
    metric_sets = {
        (method, alpha): StreamingCompetitionMetrics()
        for method in METHODS
        for alpha in ALPHA_CANDIDATES
        if alpha > 0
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
            component = (
                "global-complex"
                if method.startswith("global-")
                else "delay4-complex"
            )
            descriptor = method_descriptors[method][start:stop]
            for alpha in ALPHA_CANDIDATES:
                if alpha == 0:
                    continue
                corrected = _apply_descriptor(
                    component,
                    prediction,
                    _blend_complex_identity(descriptor, alpha),
                    delay_indices,
                )
                metric_sets[(method, alpha)].update(target, corrected)
        print(
            f"select v15 shrinkage {stop}/{len(rows)}",
            flush=True,
        )
    baseline = baseline_metrics.compute()
    selections: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        history = [
            {
                "alpha": 0.0,
                **baseline,
                "eligible": True,
            }
        ]
        best_alpha = 0.0
        best_metrics = baseline
        for alpha in ALPHA_CANDIDATES:
            if alpha == 0:
                continue
            metrics = metric_sets[(method, alpha)].compute()
            eligible = (
                float(metrics["C3_global_NMSE"])
                <= float(baseline["C3_global_NMSE"]) + nmse_tolerance
                and float(metrics["position_NMSE_q90"])
                <= float(baseline["position_NMSE_q90"])
                * q90_ratio_ceiling
            )
            history.append(
                {"alpha": alpha, **metrics, "eligible": eligible}
            )
            if eligible and float(metrics["composite_score"]) > (
                float(best_metrics["composite_score"]) + 1e-7
            ):
                best_alpha = alpha
                best_metrics = metrics
        selections[method] = {
            "selected_alpha": best_alpha,
            "inner_validation_identity": baseline,
            "inner_validation_selected": best_metrics,
            "history": history,
        }
    return baseline, selections


def fit_delay4_shrinkage(
    work_dir: Path,
    *,
    seed: int,
    inner_validation_fraction: float,
    batch_size: int,
    k_max: float,
    k_step: float,
    nmse_tolerance: float,
    q90_ratio_ceiling: float,
    max_train_samples: int,
) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    if not 0.0 < inner_validation_fraction < 1.0:
        raise ValueError("inner_validation_fraction must be in (0, 1)")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if k_max < 0.0 or k_step <= 0.0:
        raise ValueError("k_max must be nonnegative and k_step positive")
    if nmse_tolerance < 0.0:
        raise ValueError("nmse_tolerance must be nonnegative")
    if q90_ratio_ceiling < 1.0:
        raise ValueError("q90_ratio_ceiling must be at least 1")
    for filename in (TARGET_FILENAME, CALIBRATION_FILENAME):
        if (work_dir / filename).exists():
            raise FileExistsError(
                f"refusing to overwrite {work_dir / filename}"
            )
    manifest, split, positions, _, _, delay_indices = _training_arrays(work_dir)
    all_train_rows = np.asarray(split["train_indices"], dtype=np.int64)
    outer_validation_rows = np.asarray(split["val_indices"], dtype=np.int64)
    if max_train_samples > 0:
        if max_train_samples < 12 or max_train_samples > len(all_train_rows):
            raise ValueError(
                "max_train_samples must be 0 or between 12 and train size"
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
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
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
    source = _required_source_paths(Path(manifest["project_root"]))
    channels = np.load(
        source["train_channel"], mmap_mode="r", allow_pickle=False
    )
    original_indices = np.asarray(split["original_indices"], dtype=np.int64)
    started = time.time()
    (
        global_descriptors,
        delay4_descriptors,
        global_importance,
        delay4_importance,
    ) = _derive_complex_descriptors(
        rows=train_rows,
        batch_size=batch_size,
        base_targets=base_targets,
        base_power=base_power,
        delay_indices=delay_indices,
        phase=train_phase,
        scale=train_scale,
        channels=channels,
        original_indices=original_indices,
    )
    row_lookup = np.full(len(positions), -1, dtype=np.int64)
    row_lookup[train_rows] = np.arange(len(train_rows))
    inner_fit_offsets = row_lookup[inner_fit_rows]
    inner_validation_offsets = row_lookup[inner_validation_rows]
    ranges = np.linalg.norm(
        np.asarray(positions, dtype=np.float64)
        - bs_position.astype(np.float64).reshape(1, 3),
        axis=1,
    )
    inner_global_transport = _fit_transport(
        ranges[inner_fit_rows],
        global_descriptors[inner_fit_offsets],
        global_importance[inner_fit_offsets],
        k_max=k_max,
        k_step=k_step,
    )
    inner_delay4_transport = _fit_transport(
        ranges[inner_fit_rows],
        delay4_descriptors[inner_fit_offsets],
        delay4_importance[inner_fit_offsets],
        k_max=k_max,
        k_step=k_step,
    )
    inner_predictions, inner_distances = _descriptor_predictions(
        positions=positions,
        query_rows=inner_validation_rows,
        candidate_rows=inner_fit_rows,
        all_descriptor_rows=train_rows,
        global_descriptors=global_descriptors,
        delay4_descriptors=delay4_descriptors,
        global_k=inner_global_transport["radial_k"],
        delay4_k=inner_delay4_transport["radial_k"],
        bs_position=bs_position,
        permutation_seed=seed + 1,
    )
    inner_phase = train_phase[inner_validation_offsets]
    inner_scale = train_scale[inner_validation_offsets]
    inner_baseline, selections = _evaluate_alpha_grid(
        rows=inner_validation_rows,
        batch_size=batch_size,
        method_descriptors=inner_predictions,
        base_targets=base_targets,
        base_power=base_power,
        delay_indices=delay_indices,
        phase=inner_phase,
        scale=inner_scale,
        channels=channels,
        original_indices=original_indices,
        nmse_tolerance=nmse_tolerance,
        q90_ratio_ceiling=q90_ratio_ceiling,
    )
    full_global_transport = _fit_transport(
        ranges[train_rows],
        global_descriptors,
        global_importance,
        k_max=k_max,
        k_step=k_step,
    )
    full_delay4_transport = _fit_transport(
        ranges[train_rows],
        delay4_descriptors,
        delay4_importance,
        k_max=k_max,
        k_step=k_step,
    )
    np.savez_compressed(
        work_dir / TARGET_FILENAME,
        train_indices=train_rows,
        outer_validation_indices=outer_validation_rows,
        global_descriptors=global_descriptors,
        delay4_descriptors=delay4_descriptors,
        global_importance=global_importance,
        delay4_importance=delay4_importance,
        global_radial_k=full_global_transport["radial_k"],
        delay4_radial_k=full_delay4_transport["radial_k"],
    )
    result = {
        "completed_at": utc_now(),
        "fit_scope": "all correction targets, radial slopes, and shrinkage selection use outer-training positions only",
        "outer_validation_target_usage": "none",
        "train_samples_available": int(len(all_train_rows)),
        "train_samples_used": int(len(train_rows)),
        "inner_fit_samples": int(len(inner_fit_rows)),
        "inner_validation_samples": int(len(inner_validation_rows)),
        "alpha_candidates": list(ALPHA_CANDIDATES),
        "k_max": k_max,
        "k_step": k_step,
        "nmse_tolerance": nmse_tolerance,
        "q90_ratio_ceiling": q90_ratio_ceiling,
        "seed": seed,
        "inner_permutation_seed": seed + 1,
        "outer_permutation_seed": seed + 2,
        "inner_nearest_distance": {
            "mean": float(np.mean(inner_distances)),
            "median": float(np.median(inner_distances)),
            "q90": float(np.quantile(inner_distances, 0.9)),
        },
        "inner_validation_identity": inner_baseline,
        "inner_transport": {
            "global_radial_k": inner_global_transport["radial_k"].tolist(),
            "global_resultant": inner_global_transport["resultant"].tolist(),
            "delay4_radial_k": inner_delay4_transport[
                "radial_k"
            ].tolist(),
            "delay4_resultant": inner_delay4_transport[
                "resultant"
            ].tolist(),
        },
        "full_training_transport": {
            "global_radial_k": full_global_transport["radial_k"].tolist(),
            "global_resultant": full_global_transport["resultant"].tolist(),
            "delay4_radial_k": full_delay4_transport[
                "radial_k"
            ].tolist(),
            "delay4_resultant": full_delay4_transport[
                "resultant"
            ].tolist(),
        },
        "methods": selections,
        "elapsed_seconds": time.time() - started,
        "target_artifact": str(work_dir / TARGET_FILENAME),
        "evidence_level": "exploratory_post_hoc_single_outer_split",
        "known_limitation": "frozen v2 leave-one-out bases may use inner-validation positions as neighbours",
    }
    save_json(work_dir / CALIBRATION_FILENAME, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def evaluate_delay4_shrinkage(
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
    manifest, split, positions, _, _, delay_indices = _training_arrays(work_dir)
    all_train_rows = np.asarray(split["train_indices"], dtype=np.int64)
    full_validation_rows = np.asarray(split["val_indices"], dtype=np.int64)
    validation_rows = (
        full_validation_rows[:limit] if limit > 0 else full_validation_rows
    )
    formal = limit == 0
    method_names = ("v10-reference", *METHODS)
    if formal:
        outputs = [
            work_dir / f"metrics_delay4-shrinkage-v15-{method}.json"
            for method in method_names
        ]
        existing = [str(path) for path in outputs if path.exists()]
        if existing:
            raise FileExistsError(f"refusing to overwrite {existing}")
    calibration = json.loads(
        (work_dir / CALIBRATION_FILENAME).read_text(encoding="utf-8")
    )
    target_data = np.load(
        work_dir / TARGET_FILENAME, allow_pickle=False
    )
    train_rows = np.asarray(target_data["train_indices"], dtype=np.int64)
    if not np.array_equal(
        full_validation_rows,
        np.asarray(target_data["outer_validation_indices"], dtype=np.int64),
    ):
        raise RuntimeError("v15 target artifact does not match validation split")
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    phase, scale, _ = _v10_phase_scale(
        work_dir,
        positions,
        all_train_rows,
        validation_rows,
        bs_position,
        exclude_same_index=False,
    )
    descriptors, nearest_distances = _descriptor_predictions(
        positions=positions,
        query_rows=validation_rows,
        candidate_rows=train_rows,
        all_descriptor_rows=train_rows,
        global_descriptors=np.asarray(target_data["global_descriptors"]),
        delay4_descriptors=np.asarray(target_data["delay4_descriptors"]),
        global_k=np.asarray(target_data["global_radial_k"]),
        delay4_k=np.asarray(target_data["delay4_radial_k"]),
        bs_position=bs_position,
        permutation_seed=int(calibration["outer_permutation_seed"]),
    )
    selected_alpha = {
        method: float(
            calibration["methods"][method]["selected_alpha"]
        )
        for method in METHODS
    }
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
            component = (
                "global-complex"
                if method.startswith("global-")
                else "delay4-complex"
            )
            alpha = selected_alpha[method]
            if alpha == 0.0:
                corrected = prediction
            else:
                corrected = _apply_descriptor(
                    component,
                    prediction,
                    _blend_complex_identity(
                        descriptors[method][start:stop],
                        alpha,
                    ),
                    delay_indices,
                )
            metrics[method].update(target, corrected)
        print(
            f"evaluate v15 {stop}/{len(validation_rows)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    results: dict[str, dict[str, Any]] = {}
    for method in method_names:
        result = metrics[method].compute()
        result.update(
            {
                "method": f"delay4-shrinkage-v15-{method}",
                "completed_at": utc_now(),
                "validation_indices_count": int(len(validation_rows)),
                "selected_alpha": (
                    0.0
                    if method == "v10-reference"
                    else selected_alpha[method]
                ),
                "candidate_scope": "outer-training positions only",
                "outer_validation_target_usage": "evaluation only; never used for fitting or selection",
                "nearest_distance_mean": float(
                    np.mean(nearest_distances)
                ),
                "evidence_level": "exploratory_post_hoc_single_outer_split",
                "elapsed_seconds": time.time() - started,
            }
        )
        if formal:
            save_json(
                work_dir
                / f"metrics_delay4-shrinkage-v15-{method}.json",
                result,
            )
        results[method] = result
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def report_delay4_shrinkage(work_dir: Path) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    output = work_dir / REPORT_FILENAME
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    metrics = {}
    for method in ("v10-reference", *METHODS):
        path = work_dir / f"metrics_delay4-shrinkage-v15-{method}.json"
        if not path.exists():
            raise FileNotFoundError(path)
        metrics[method] = json.loads(path.read_text(encoding="utf-8"))
    calibration = json.loads(
        (work_dir / CALIBRATION_FILENAME).read_text(encoding="utf-8")
    )
    baseline = metrics["v10-reference"]
    proposed = metrics["delay4-transport"]
    raw = metrics["delay4-raw"]
    shuffled = metrics["delay4-transport-shuffled"]
    checks = {
        "selected_nonzero_alpha": float(proposed["selected_alpha"]) > 0,
        "composite_gain_at_least_0p001": float(
            proposed["composite_score"]
        )
        >= float(baseline["composite_score"]) + 0.001,
        "beats_raw_by_0p0003": float(proposed["composite_score"])
        >= float(raw["composite_score"]) + 0.0003,
        "beats_shuffled_by_0p0003": float(proposed["composite_score"])
        >= float(shuffled["composite_score"]) + 0.0003,
        "global_nmse_no_more_than_0p02_worse": float(
            proposed["C3_global_NMSE"]
        )
        <= float(baseline["C3_global_NMSE"]) + 0.02,
        "q90_no_more_than_5_percent_worse": float(
            proposed["position_NMSE_q90"]
        )
        <= float(baseline["position_NMSE_q90"]) * 1.05,
    }
    global_candidate = metrics["global-transport"]
    global_raw = metrics["global-raw"]
    global_shuffled = metrics["global-transport-shuffled"]
    global_checks = {
        "selected_nonzero_alpha": float(
            global_candidate["selected_alpha"]
        )
        > 0,
        "composite_gain_at_least_0p001": float(
            global_candidate["composite_score"]
        )
        >= float(baseline["composite_score"]) + 0.001,
        "beats_raw_by_0p0003": float(
            global_candidate["composite_score"]
        )
        >= float(global_raw["composite_score"]) + 0.0003,
        "beats_shuffled_by_0p0003": float(
            global_candidate["composite_score"]
        )
        >= float(global_shuffled["composite_score"]) + 0.0003,
        "global_nmse_safe": float(global_candidate["C3_global_NMSE"])
        <= float(baseline["C3_global_NMSE"]) + 0.02,
        "q90_safe": float(global_candidate["position_NMSE_q90"])
        <= float(baseline["position_NMSE_q90"]) * 1.05,
    }
    if all(checks.values()):
        decision = "retain_delay4_transport"
    elif all(global_checks.values()):
        decision = "retain_global_transport_only"
    else:
        decision = "stop_neighbour_complex_correction"
    report = {
        "completed_at": utc_now(),
        "decision": decision,
        "delay4_predeclared_checks": checks,
        "global_fallback_checks": global_checks,
        "selected_alphas": {
            method: calibration["methods"][method]["selected_alpha"]
            for method in METHODS
        },
        "metrics": metrics,
        "evidence_level": "exploratory_post_hoc_single_outer_split",
    }
    save_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report
