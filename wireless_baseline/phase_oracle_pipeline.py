from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .local_pipeline import _training_arrays
from .metrics import StreamingCompetitionMetrics
from .pipeline import _required_source_paths, save_json, utc_now
from .robust_map_pipeline import BASE_POWER_FILENAME, BASE_TARGET_FILENAME
from .transforms import (
    channel_to_grid_np,
    grid_to_channel_np,
    normalized_target_to_channel_np,
)


def _optimal_coefficient(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    reduce_axes: tuple[int, ...],
    unit_modulus: bool,
) -> np.ndarray:
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    correlation = np.sum(
        np.conj(prediction) * target,
        axis=reduce_axes,
        keepdims=True,
        dtype=np.complex128,
    )
    coefficient = np.ones_like(correlation, dtype=np.complex128)
    if unit_modulus:
        magnitude = np.abs(correlation)
        valid = magnitude > 1e-30
        coefficient[valid] = correlation[valid] / magnitude[valid]
    else:
        denominator = np.sum(
            np.abs(prediction) ** 2,
            axis=reduce_axes,
            keepdims=True,
            dtype=np.float64,
        )
        valid = denominator > 1e-30
        coefficient[valid] = correlation[valid] / denominator[valid]
    return coefficient.astype(np.complex64)


def _apply_global_oracle(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    unit_modulus: bool,
) -> tuple[np.ndarray, np.ndarray]:
    coefficient = _optimal_coefficient(
        prediction,
        target,
        reduce_axes=(1, 2, 3),
        unit_modulus=unit_modulus,
    )
    return (prediction * coefficient).astype(np.complex64), coefficient


def _apply_per_ue_phase_oracle(
    prediction: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    coefficient = _optimal_coefficient(
        prediction,
        target,
        reduce_axes=(1, 3),
        unit_modulus=True,
    )
    return (prediction * coefficient).astype(np.complex64), coefficient


def _apply_per_delay_phase_oracle(
    prediction: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    prediction_delay = np.fft.ifft(
        channel_to_grid_np(prediction), axis=-1, norm="ortho"
    )
    target_delay = np.fft.ifft(
        channel_to_grid_np(target), axis=-1, norm="ortho"
    )
    coefficient = _optimal_coefficient(
        prediction_delay,
        target_delay,
        reduce_axes=(1, 2, 3, 4),
        unit_modulus=True,
    )
    corrected_delay = prediction_delay * coefficient
    corrected_grid = np.fft.fft(corrected_delay, axis=-1, norm="ortho")
    return grid_to_channel_np(corrected_grid).astype(np.complex64), coefficient


def _metric_result(
    method: str,
    metrics: StreamingCompetitionMetrics,
    *,
    validation_count: int,
    degrees_of_freedom: int,
    elapsed_seconds: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result = metrics.compute()
    result.update(
        {
            "method": method,
            "completed_at": utc_now(),
            "validation_indices_count": validation_count,
            "oracle_complex_degrees_of_freedom_per_position": degrees_of_freedom,
            "validation_target_usage": "diagnostic oracle only; never used for fitting or selection",
            "evidence_level": "diagnostic_oracle",
            "elapsed_seconds": elapsed_seconds,
            **(extra or {}),
        }
    )
    return result


def evaluate_nmse_phase_oracles(
    work_dir: Path,
    *,
    batch_size: int,
    limit: int,
) -> dict[str, dict[str, Any]]:
    work_dir = work_dir.resolve()
    manifest, split, _, _, _, delay_indices = _training_arrays(work_dir)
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
    metric_sets = {
        "v2-reference": StreamingCompetitionMetrics(),
        "global-phase": StreamingCompetitionMetrics(),
        "global-complex": StreamingCompetitionMetrics(),
        "per-ue-phase": StreamingCompetitionMetrics(),
        "per-delay-phase": StreamingCompetitionMetrics(),
    }
    global_complex_magnitudes: list[float] = []
    started = time.time()
    for start in range(0, len(val_indices), batch_size):
        stop = min(len(val_indices), start + batch_size)
        query = val_indices[start:stop]
        prediction = normalized_target_to_channel_np(
            np.asarray(base_targets[query], dtype=np.float32),
            np.asarray(base_power[query], dtype=np.float32),
            delay_indices,
        )
        target = np.stack(
            [
                np.asarray(channels[int(original_indices[int(local_idx)])])
                for local_idx in query
            ],
            axis=0,
        )
        global_phase, _ = _apply_global_oracle(
            prediction, target, unit_modulus=True
        )
        global_complex, global_complex_coefficient = _apply_global_oracle(
            prediction, target, unit_modulus=False
        )
        per_ue_phase, _ = _apply_per_ue_phase_oracle(prediction, target)
        per_delay_phase, _ = _apply_per_delay_phase_oracle(prediction, target)
        global_complex_magnitudes.extend(
            np.abs(global_complex_coefficient).reshape(-1).astype(float).tolist()
        )
        variants = {
            "v2-reference": prediction,
            "global-phase": global_phase,
            "global-complex": global_complex,
            "per-ue-phase": per_ue_phase,
            "per-delay-phase": per_delay_phase,
        }
        for offset in range(len(query)):
            for name, variant in variants.items():
                metric_sets[name].update(target[offset], variant[offset])
        print(
            f"evaluate NMSE phase oracles {stop}/{len(val_indices)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    degrees_of_freedom = {
        "v2-reference": 0,
        "global-phase": 1,
        "global-complex": 1,
        "per-ue-phase": 4,
        "per-delay-phase": 192,
    }
    results: dict[str, dict[str, Any]] = {}
    elapsed = time.time() - started
    for name, metrics in metric_sets.items():
        method = f"nmse-{name}-oracle-v7"
        extra: dict[str, Any] = {
            "candidate_source": "frozen-v2 prediction",
            "phase_fit_scope": "each validation target independently; oracle only",
        }
        if name == "global-complex":
            values = np.asarray(global_complex_magnitudes, dtype=np.float64)
            extra["optimal_scalar_magnitude"] = {
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "q10": float(np.quantile(values, 0.1)),
                "q90": float(np.quantile(values, 0.9)),
            }
        result = _metric_result(
            method,
            metrics,
            validation_count=len(val_indices),
            degrees_of_freedom=degrees_of_freedom[name],
            elapsed_seconds=elapsed,
            extra=extra,
        )
        output = work_dir / f"metrics_{method}.json"
        if output.exists():
            raise FileExistsError(f"{output} already exists; refusing to overwrite")
        save_json(output, result)
        results[name] = result
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results
