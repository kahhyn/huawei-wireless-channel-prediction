from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .bounded_pas_predictor_pipeline import _v10_phase_scale
from .delay4_shrinkage_pipeline import (
    ALPHA_CANDIDATES,
    _blend_complex_identity,
)
from .headroom_attribution_pipeline import (
    _apply_descriptor,
    _delay_groups,
    _true_channels,
    _v10_predictions,
)
from .local_pipeline import _training_arrays
from .metrics import StreamingCompetitionMetrics
from .pipeline import _required_source_paths, save_json, utc_now
from .robust_map_pipeline import BASE_POWER_FILENAME, BASE_TARGET_FILENAME
from .transforms import channel_to_grid_np


CHECKPOINT_FILENAME = "delay_amplitude_v16.npz"
CALIBRATION_FILENAME = "delay_amplitude_v16.json"
REPORT_FILENAME = "delay_amplitude_v16_report.json"
METHODS = (
    "global-amplitude",
    "delay4-amplitude",
    "delay4-complex",
)
COEFFICIENT_BOUNDS = (0.5, 1.5)
NUMERICAL_TOLERANCE = 1e-10


def _derive_sufficient_statistics(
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
    global_correlation: list[np.ndarray] = []
    global_power: list[np.ndarray] = []
    delay4_correlation: list[np.ndarray] = []
    delay4_power: list[np.ndarray] = []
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
        global_correlation.append(
            np.sum(
                np.conj(prediction) * target,
                axis=(1, 2, 3),
                dtype=np.complex128,
            )[:, None]
        )
        global_power.append(
            np.sum(
                np.abs(prediction) ** 2,
                axis=(1, 2, 3),
                dtype=np.float64,
            )[:, None]
        )

        prediction_delay = np.fft.ifft(
            channel_to_grid_np(prediction), axis=-1, norm="ortho"
        )
        target_delay = np.fft.ifft(
            channel_to_grid_np(target), axis=-1, norm="ortho"
        )
        batch_correlation = np.empty(
            (len(query), 4), dtype=np.complex128
        )
        batch_power = np.empty((len(query), 4), dtype=np.float64)
        for group_index, indices in enumerate(_delay_groups(delay_indices)):
            batch_correlation[:, group_index] = np.sum(
                np.conj(prediction_delay[..., indices])
                * target_delay[..., indices],
                axis=(1, 2, 3, 4, 5),
                dtype=np.complex128,
            )
            batch_power[:, group_index] = np.sum(
                np.abs(prediction_delay[..., indices]) ** 2,
                axis=(1, 2, 3, 4, 5),
                dtype=np.float64,
            )
        delay4_correlation.append(batch_correlation)
        delay4_power.append(batch_power)
        print(
            f"derive v16 sufficient statistics {stop}/{len(rows)}",
            flush=True,
        )
    return (
        np.concatenate(global_correlation, axis=0),
        np.concatenate(global_power, axis=0),
        np.concatenate(delay4_correlation, axis=0),
        np.concatenate(delay4_power, axis=0),
    )


def _clip_complex_coefficient(
    coefficient: np.ndarray,
    bounds: tuple[float, float] = COEFFICIENT_BOUNDS,
) -> np.ndarray:
    value = np.asarray(coefficient, dtype=np.complex128)
    magnitude = np.abs(value)
    direction = np.ones_like(value)
    valid = magnitude > 1e-30
    direction[valid] = value[valid] / magnitude[valid]
    return (
        direction * np.clip(magnitude, bounds[0], bounds[1])
    ).astype(np.complex64)


def _fit_constant_coefficient(
    correlation: np.ndarray,
    prediction_power: np.ndarray,
    *,
    amplitude_only: bool,
    bounds: tuple[float, float] = COEFFICIENT_BOUNDS,
) -> np.ndarray:
    numerator = np.sum(
        np.asarray(correlation, dtype=np.complex128),
        axis=0,
        dtype=np.complex128,
    )
    denominator = np.sum(
        np.asarray(prediction_power, dtype=np.float64),
        axis=0,
        dtype=np.float64,
    )
    if numerator.shape != denominator.shape:
        raise ValueError("correlation and prediction power shapes differ")
    if amplitude_only:
        coefficient = np.ones_like(denominator, dtype=np.float64)
        valid = denominator > 1e-30
        coefficient[valid] = np.real(numerator[valid]) / denominator[valid]
        return np.clip(coefficient, bounds[0], bounds[1]).astype(
            np.float32
        )
    coefficient = np.ones_like(numerator, dtype=np.complex128)
    valid = denominator > 1e-30
    coefficient[valid] = numerator[valid] / denominator[valid]
    return _clip_complex_coefficient(coefficient, bounds)


def _fit_methods(
    global_correlation: np.ndarray,
    global_power: np.ndarray,
    delay4_correlation: np.ndarray,
    delay4_power: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        "global-amplitude": _fit_constant_coefficient(
            global_correlation,
            global_power,
            amplitude_only=True,
        ).astype(np.complex64),
        "delay4-amplitude": _fit_constant_coefficient(
            delay4_correlation,
            delay4_power,
            amplitude_only=True,
        ).astype(np.complex64),
        "delay4-complex": _fit_constant_coefficient(
            delay4_correlation,
            delay4_power,
            amplitude_only=False,
        ),
    }


def _apply_method(
    method: str,
    prediction: np.ndarray,
    coefficient: np.ndarray,
    alpha: float,
    delay_indices: np.ndarray,
) -> np.ndarray:
    if alpha == 0.0:
        return prediction
    blended = _blend_complex_identity(coefficient, alpha)
    descriptor = np.broadcast_to(
        blended.reshape(1, -1), (len(prediction), len(blended))
    )
    component = (
        "global-complex"
        if method == "global-amplitude"
        else "delay4-complex"
    )
    return _apply_descriptor(
        component, prediction, descriptor, delay_indices
    )


def _evaluate_alpha_grid(
    *,
    rows: np.ndarray,
    batch_size: int,
    coefficients: dict[str, np.ndarray],
    base_targets: np.ndarray,
    base_power: np.ndarray,
    delay_indices: np.ndarray,
    phase: np.ndarray,
    scale: np.ndarray,
    channels: np.ndarray,
    original_indices: np.ndarray,
    pas_tolerance: float,
    nmse_tolerance: float,
    q90_ratio_ceiling: float,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    baseline_metrics = StreamingCompetitionMetrics()
    candidates = {
        (method, alpha): StreamingCompetitionMetrics()
        for method in METHODS
        for alpha in ALPHA_CANDIDATES
        if alpha > 0.0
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
            for alpha in ALPHA_CANDIDATES:
                if alpha == 0.0:
                    continue
                corrected = _apply_method(
                    method,
                    prediction,
                    coefficients[method],
                    alpha,
                    delay_indices,
                )
                candidates[(method, alpha)].update(target, corrected)
        print(
            f"select v16 shrinkage {stop}/{len(rows)}",
            flush=True,
        )
    baseline = baseline_metrics.compute()
    selections: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        history = [{"alpha": 0.0, **baseline, "eligible": True}]
        best_alpha = 0.0
        best_metrics = baseline
        for alpha in ALPHA_CANDIDATES:
            if alpha == 0.0:
                continue
            metrics = candidates[(method, alpha)].compute()
            eligible = (
                float(metrics["C1_PAS_cosine"])
                >= float(baseline["C1_PAS_cosine"]) - pas_tolerance
                and float(metrics["C2_PDP_cosine"])
                >= float(baseline["C2_PDP_cosine"])
                - NUMERICAL_TOLERANCE
                and float(metrics["C3_global_NMSE"])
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


def fit_delay_amplitude_calibration(
    work_dir: Path,
    *,
    seed: int,
    inner_validation_fraction: float,
    batch_size: int,
    pas_tolerance: float,
    nmse_tolerance: float,
    q90_ratio_ceiling: float,
    max_train_samples: int,
) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    if not 0.0 < inner_validation_fraction < 1.0:
        raise ValueError("inner_validation_fraction must be in (0, 1)")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if pas_tolerance < 0.0 or nmse_tolerance < 0.0:
        raise ValueError("metric tolerances must be nonnegative")
    if q90_ratio_ceiling < 1.0:
        raise ValueError("q90_ratio_ceiling must be at least 1")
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
        global_correlation,
        global_power,
        delay4_correlation,
        delay4_power,
    ) = _derive_sufficient_statistics(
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
    if np.any(inner_fit_offsets < 0) or np.any(
        inner_validation_offsets < 0
    ):
        raise RuntimeError("inner split lookup failed")
    inner_coefficients = _fit_methods(
        global_correlation[inner_fit_offsets],
        global_power[inner_fit_offsets],
        delay4_correlation[inner_fit_offsets],
        delay4_power[inner_fit_offsets],
    )
    inner_baseline, selections = _evaluate_alpha_grid(
        rows=inner_validation_rows,
        batch_size=batch_size,
        coefficients=inner_coefficients,
        base_targets=base_targets,
        base_power=base_power,
        delay_indices=delay_indices,
        phase=train_phase[inner_validation_offsets],
        scale=train_scale[inner_validation_offsets],
        channels=channels,
        original_indices=original_indices,
        pas_tolerance=pas_tolerance,
        nmse_tolerance=nmse_tolerance,
        q90_ratio_ceiling=q90_ratio_ceiling,
    )
    full_coefficients = _fit_methods(
        global_correlation,
        global_power,
        delay4_correlation,
        delay4_power,
    )
    np.savez_compressed(
        work_dir / CHECKPOINT_FILENAME,
        train_indices=train_rows,
        outer_validation_indices=outer_validation_rows,
        global_amplitude=full_coefficients["global-amplitude"],
        delay4_amplitude=full_coefficients["delay4-amplitude"],
        delay4_complex=full_coefficients["delay4-complex"],
    )
    result = {
        "completed_at": utc_now(),
        "work_dir": str(work_dir),
        "environment": manifest.get("environment"),
        "fit_scope": "all coefficients and shrinkage choices use outer-training positions only",
        "outer_validation_target_usage": "none",
        "train_samples_available": int(len(all_train_rows)),
        "train_samples_used": int(len(train_rows)),
        "inner_fit_samples": int(len(inner_fit_rows)),
        "inner_validation_samples": int(len(inner_validation_rows)),
        "seed": seed,
        "alpha_candidates": list(ALPHA_CANDIDATES),
        "coefficient_bounds": list(COEFFICIENT_BOUNDS),
        "pas_tolerance": pas_tolerance,
        "nmse_tolerance": nmse_tolerance,
        "q90_ratio_ceiling": q90_ratio_ceiling,
        "delay_groups": [
            group.tolist() for group in _delay_groups(delay_indices)
        ],
        "inner_validation_identity": inner_baseline,
        "inner_fit_coefficients": {
            method: {
                "real": np.real(value).tolist(),
                "imag": np.imag(value).tolist(),
                "magnitude": np.abs(value).tolist(),
                "phase": np.angle(value).tolist(),
            }
            for method, value in inner_coefficients.items()
        },
        "full_training_coefficients": {
            method: {
                "real": np.real(value).tolist(),
                "imag": np.imag(value).tolist(),
                "magnitude": np.abs(value).tolist(),
                "phase": np.angle(value).tolist(),
            }
            for method, value in full_coefficients.items()
        },
        "methods": selections,
        "elapsed_seconds": time.time() - started,
        "checkpoint": str(work_dir / CHECKPOINT_FILENAME),
        "evidence_level": "exploratory_post_hoc_single_outer_split",
        "known_limitation": "frozen v2 leave-one-out bases may use inner-validation positions as neighbours",
    }
    save_json(work_dir / CALIBRATION_FILENAME, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def evaluate_delay_amplitude_calibration(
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
    all_train_rows = np.asarray(split["train_indices"], dtype=np.int64)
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
            work_dir / f"metrics_delay-amplitude-v16-{method}.json"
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
        raise RuntimeError("v16 checkpoint does not match validation split")
    coefficients = {
        "global-amplitude": np.asarray(checkpoint["global_amplitude"]),
        "delay4-amplitude": np.asarray(checkpoint["delay4_amplitude"]),
        "delay4-complex": np.asarray(checkpoint["delay4_complex"]),
    }
    selected_alpha = {
        method: float(calibration["methods"][method]["selected_alpha"])
        for method in METHODS
    }
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    phase, scale, _ = _v10_phase_scale(
        work_dir,
        positions,
        all_train_rows,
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
            corrected = _apply_method(
                method,
                prediction,
                coefficients[method],
                selected_alpha[method],
                delay_indices,
            )
            metrics[method].update(target, corrected)
        print(
            f"evaluate v16 {stop}/{len(validation_rows)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    results: dict[str, dict[str, Any]] = {}
    for method in method_names:
        result = metrics[method].compute()
        result.update(
            {
                "method": f"delay-amplitude-v16-{method}",
                "completed_at": utc_now(),
                "validation_indices_count": int(len(validation_rows)),
                "selected_alpha": (
                    0.0
                    if method == "v10-reference"
                    else selected_alpha[method]
                ),
                "coefficient": (
                    None
                    if method == "v10-reference"
                    else {
                        "real": np.real(coefficients[method]).tolist(),
                        "imag": np.imag(coefficients[method]).tolist(),
                        "magnitude": np.abs(coefficients[method]).tolist(),
                        "phase": np.angle(coefficients[method]).tolist(),
                    }
                ),
                "outer_validation_target_usage": "evaluation only; never used for fitting or selection",
                "evidence_level": "exploratory_post_hoc_single_outer_split",
                "elapsed_seconds": time.time() - started,
            }
        )
        if formal:
            save_json(
                work_dir
                / f"metrics_delay-amplitude-v16-{method}.json",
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
        "selected_nonzero_alpha": float(candidate["selected_alpha"]) > 0.0,
        "composite_gain_at_least_0p001": float(
            candidate["composite_score"]
        )
        >= float(baseline["composite_score"]) + 0.001,
        "pdp_gain_at_least_0p001": float(candidate["C2_PDP_cosine"])
        >= float(baseline["C2_PDP_cosine"]) + 0.001,
        "global_nmse_improves_by_0p002": float(
            candidate["C3_global_NMSE"]
        )
        <= float(baseline["C3_global_NMSE"]) - 0.002,
        "pas_no_more_than_0p001_worse": float(
            candidate["C1_PAS_cosine"]
        )
        >= float(baseline["C1_PAS_cosine"]) - 0.001,
        "q90_no_more_than_2_percent_worse": float(
            candidate["position_NMSE_q90"]
        )
        <= float(baseline["position_NMSE_q90"]) * 1.02,
    }


def _global_amplitude_checks(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, bool]:
    return {
        "selected_nonzero_alpha": float(candidate["selected_alpha"]) > 0.0,
        "composite_gain_at_least_0p001": float(
            candidate["composite_score"]
        )
        >= float(baseline["composite_score"]) + 0.001,
        "global_nmse_improves_by_0p002": float(
            candidate["C3_global_NMSE"]
        )
        <= float(baseline["C3_global_NMSE"]) - 0.002,
        "pas_scale_invariant_and_safe": float(
            candidate["C1_PAS_cosine"]
        )
        >= float(baseline["C1_PAS_cosine"]) - 1e-8,
        "pdp_scale_invariant_and_safe": float(
            candidate["C2_PDP_cosine"]
        )
        >= float(baseline["C2_PDP_cosine"]) - 1e-8,
        "q90_no_more_than_2_percent_worse": float(
            candidate["position_NMSE_q90"]
        )
        <= float(baseline["position_NMSE_q90"]) * 1.02,
    }


def report_delay_amplitude_calibration(
    work_dir: Path,
) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    output = work_dir / REPORT_FILENAME
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    metrics = {}
    for method in ("v10-reference", *METHODS):
        path = work_dir / f"metrics_delay-amplitude-v16-{method}.json"
        if not path.exists():
            raise FileNotFoundError(path)
        metrics[method] = json.loads(path.read_text(encoding="utf-8"))
    calibration = json.loads(
        (work_dir / CALIBRATION_FILENAME).read_text(encoding="utf-8")
    )
    baseline = metrics["v10-reference"]
    global_candidate = metrics["global-amplitude"]
    amplitude_candidate = metrics["delay4-amplitude"]
    complex_candidate = metrics["delay4-complex"]
    global_checks = _global_amplitude_checks(
        global_candidate, baseline
    )
    amplitude_checks = {
        **_general_checks(amplitude_candidate, baseline),
        "beats_global_amplitude_by_0p0003": float(
            amplitude_candidate["composite_score"]
        )
        >= float(global_candidate["composite_score"]) + 0.0003,
    }
    complex_checks = {
        **_general_checks(complex_candidate, baseline),
        "beats_delay4_amplitude_by_0p0003": float(
            complex_candidate["composite_score"]
        )
        >= float(amplitude_candidate["composite_score"]) + 0.0003,
    }
    if all(complex_checks.values()):
        decision = "retain_delay4_complex"
    elif all(amplitude_checks.values()):
        decision = "retain_delay4_amplitude"
    elif all(global_checks.values()):
        decision = "retain_global_amplitude_only"
    else:
        decision = "stop_constant_calibration"
    report = {
        "completed_at": utc_now(),
        "decision": decision,
        "delay4_amplitude_predeclared_checks": amplitude_checks,
        "delay4_complex_ablation_checks": complex_checks,
        "global_amplitude_fallback_checks": global_checks,
        "selected_alphas": {
            method: calibration["methods"][method]["selected_alpha"]
            for method in METHODS
        },
        "full_training_coefficients": calibration[
            "full_training_coefficients"
        ],
        "metrics": metrics,
        "evidence_level": "exploratory_post_hoc_single_outer_split",
    }
    save_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report
