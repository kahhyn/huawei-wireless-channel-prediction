from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .confidence_scale_pipeline import (
    MODEL_FILENAME as CONFIDENCE_MODEL_FILENAME,
    POINTCLOUD_COLUMNS,
    _predict_weighted_ridge,
    _unpack_model,
)
from .local_neural import nearest_training_neighbours
from .local_pipeline import _training_arrays
from .metrics import StreamingCompetitionMetrics
from .pipeline import _required_source_paths, save_json, utc_now
from .pointcloud_gate_pipeline import POINTCLOUD_FEATURE_FILENAME, _basic_geometry
from .robust_map_pipeline import BASE_POWER_FILENAME, BASE_TARGET_FILENAME
from .transforms import channel_to_grid_np, grid_to_channel_np, normalized_target_to_channel_np


ORACLE_SUMMARY_FILENAME = "spectral_oracle_v11.json"


def _project_pas(
    prediction: np.ndarray, target: np.ndarray, *, eps: float = 1e-20
) -> np.ndarray:
    pred_grid = channel_to_grid_np(prediction)
    target_grid = channel_to_grid_np(target)
    pred_angle = np.fft.fft2(pred_grid, axes=(-4, -3), norm="ortho")
    target_angle = np.fft.fft2(target_grid, axes=(-4, -3), norm="ortho")
    pred_power = np.sum(np.abs(pred_angle) ** 2, axis=-5, keepdims=True)
    target_power = np.sum(np.abs(target_angle) ** 2, axis=-5, keepdims=True)
    scale = np.sqrt(
        np.divide(
            target_power,
            pred_power,
            out=np.zeros_like(target_power, dtype=np.float64),
            where=pred_power > eps,
        )
    )
    corrected = pred_angle * scale
    zero_group = np.squeeze(pred_power <= eps, axis=-5)
    if np.any(zero_group):
        target_amplitude = np.sqrt(np.squeeze(target_power, axis=-5))
        first_polarization = corrected[..., 0, :, :, :, :]
        corrected[..., 0, :, :, :, :] = np.where(
            zero_group, target_amplitude, first_polarization
        )
    corrected_grid = np.fft.ifft2(corrected, axes=(-4, -3), norm="ortho")
    return grid_to_channel_np(corrected_grid).astype(np.complex64)


def _project_pdp(
    prediction: np.ndarray, target: np.ndarray, *, eps: float = 1e-20
) -> np.ndarray:
    pred_grid = channel_to_grid_np(prediction)
    target_grid = channel_to_grid_np(target)
    pred_delay = np.fft.ifft(pred_grid, axis=-1, norm="ortho")
    target_delay = np.fft.ifft(target_grid, axis=-1, norm="ortho")
    pred_power = np.abs(pred_delay) ** 2
    target_power = np.abs(target_delay) ** 2
    pred_magnitude = np.sqrt(pred_power)
    target_magnitude = np.sqrt(target_power)
    unit_phase = np.divide(
        pred_delay,
        pred_magnitude,
        out=np.ones_like(pred_delay, dtype=np.complex64),
        where=pred_power > eps,
    )
    corrected = unit_phase * target_magnitude
    corrected_grid = np.fft.fft(corrected, axis=-1, norm="ortho")
    return grid_to_channel_np(corrected_grid).astype(np.complex64)


def _constraint_errors(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred_grid = channel_to_grid_np(prediction)
    target_grid = channel_to_grid_np(target)
    pred_angle = np.fft.fft2(pred_grid, axes=(-4, -3), norm="ortho")
    target_angle = np.fft.fft2(target_grid, axes=(-4, -3), norm="ortho")
    pred_pas = np.sum(np.abs(pred_angle) ** 2, axis=-5)
    target_pas = np.sum(np.abs(target_angle) ** 2, axis=-5)
    pred_delay = np.fft.ifft(pred_grid, axis=-1, norm="ortho")
    target_delay = np.fft.ifft(target_grid, axis=-1, norm="ortho")
    pred_pdp = np.abs(pred_delay) ** 2
    target_pdp = np.abs(target_delay) ** 2
    return {
        "pas_relative_l1": float(
            np.sum(np.abs(pred_pas - target_pas), dtype=np.float64)
            / max(float(np.sum(target_pas, dtype=np.float64)), 1e-30)
        ),
        "pdp_relative_l1": float(
            np.sum(np.abs(pred_pdp - target_pdp), dtype=np.float64)
            / max(float(np.sum(target_pdp, dtype=np.float64)), 1e-30)
        ),
    }


def _v10_phase_and_scale(
    work_dir: Path,
    positions: np.ndarray,
    train_indices: np.ndarray,
    query_indices: np.ndarray,
    bs_position: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    checkpoint = np.load(
        work_dir / CONFIDENCE_MODEL_FILENAME, allow_pickle=False
    )
    anchor, _ = nearest_training_neighbours(
        positions, query_indices, train_indices, 1, exclude_same_index=False
    )
    basic, range_delta = _basic_geometry(
        positions, query_indices, anchor[:, 0], bs_position
    )
    pointcloud = np.load(
        work_dir / POINTCLOUD_FEATURE_FILENAME, allow_pickle=False
    )["features"]
    point_features = np.asarray(pointcloud[query_indices][:, POINTCLOUD_COLUMNS])
    combined = np.concatenate([basic, point_features], axis=1).astype(np.float32)
    scale = np.clip(
        _predict_weighted_ridge(_unpack_model("point", checkpoint), combined),
        float(checkpoint["scale_floor"]),
        float(checkpoint["scale_ceiling"]),
    )
    bias = np.asarray(checkpoint["radial_bias"], dtype=np.float64)
    phase = (
        complex(float(bias[0]), float(bias[1]))
        * np.exp(1j * float(checkpoint["radial_k"]) * range_delta)
    ).astype(np.complex64)
    return phase, scale


def evaluate_spectral_oracles(
    work_dir: Path,
    *,
    batch_size: int,
    limit: int,
    alternating_iterations: int,
) -> dict[str, dict[str, Any]]:
    work_dir = work_dir.resolve()
    manifest, split, positions, _, _, delay_indices = _training_arrays(work_dir)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    if limit > 0:
        val_indices = val_indices[:limit]
    names = (
        "v10-reference",
        "perfect-pas",
        "perfect-pdp",
        "alternating-pdp-last",
        "alternating-pas-last",
    )
    outputs = [
        work_dir / f"metrics_spectral-oracle-v11-{name}.json" for name in names
    ]
    if limit == 0:
        existing = [str(path) for path in outputs if path.exists()]
        if existing:
            raise FileExistsError(f"v11 oracle metric artifacts already exist: {existing}")
        if (work_dir / ORACLE_SUMMARY_FILENAME).exists():
            raise FileExistsError(f"{ORACLE_SUMMARY_FILENAME} already exists")
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    phase, scale = _v10_phase_and_scale(
        work_dir, positions, train_indices, val_indices, bs_position
    )
    source = _required_source_paths(Path(manifest["project_root"]))
    channels = np.load(source["train_channel"], mmap_mode="r", allow_pickle=False)
    original_indices = np.asarray(split["original_indices"], dtype=np.int64)
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_power = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )
    metric_sets = {name: StreamingCompetitionMetrics() for name in names}
    constraint_sums = {
        name: {"pas_relative_l1": 0.0, "pdp_relative_l1": 0.0, "count": 0}
        for name in names
    }
    started = time.time()
    for start in range(0, len(val_indices), batch_size):
        stop = min(len(val_indices), start + batch_size)
        query = val_indices[start:stop]
        base = normalized_target_to_channel_np(
            np.asarray(base_targets[query], dtype=np.float32),
            np.asarray(base_power[query], dtype=np.float32),
            delay_indices,
        )
        prediction = (
            base
            * phase[start:stop, None, None, None]
            * scale[start:stop, None, None, None]
        ).astype(np.complex64)
        target = np.stack(
            [
                np.asarray(channels[int(original_indices[int(local_idx)])])
                for local_idx in query
            ]
        )
        perfect_pas = _project_pas(prediction, target)
        perfect_pdp = _project_pdp(prediction, target)
        alternating = prediction
        for _ in range(alternating_iterations):
            alternating = _project_pas(alternating, target)
            alternating = _project_pdp(alternating, target)
        alternating_pdp_last = alternating
        alternating_pas_last = _project_pas(alternating_pdp_last, target)
        variants = {
            "v10-reference": prediction,
            "perfect-pas": perfect_pas,
            "perfect-pdp": perfect_pdp,
            "alternating-pdp-last": alternating_pdp_last,
            "alternating-pas-last": alternating_pas_last,
        }
        for name, value in variants.items():
            metric_sets[name].update(target, value)
            errors = _constraint_errors(value, target)
            count = len(query)
            constraint_sums[name]["pas_relative_l1"] += errors["pas_relative_l1"] * count
            constraint_sums[name]["pdp_relative_l1"] += errors["pdp_relative_l1"] * count
            constraint_sums[name]["count"] += count
        print(
            f"evaluate spectral oracles {stop}/{len(val_indices)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    results: dict[str, dict[str, Any]] = {}
    for name, metrics in metric_sets.items():
        result = metrics.compute()
        count = max(int(constraint_sums[name]["count"]), 1)
        result.update(
            {
                "method": f"spectral-oracle-v11-{name}",
                "completed_at": utc_now(),
                "validation_indices_count": int(len(val_indices)),
                "base_model": "confidence-scale-v10-pointcloud-ridge-scale",
                "alternating_iterations": alternating_iterations,
                "pas_constraint_relative_l1": constraint_sums[name]["pas_relative_l1"] / count,
                "pdp_constraint_relative_l1": constraint_sums[name]["pdp_relative_l1"] / count,
                "validation_target_usage": "diagnostic oracle construction and evaluation",
                "deployable": False,
                "evidence_level": "diagnostic_oracle",
                "elapsed_seconds": time.time() - started,
            }
        )
        if limit == 0:
            save_json(work_dir / f"metrics_{result['method']}.json", result)
        results[name] = result
    summary = {
        "completed_at": utc_now(),
        "research_question": "spectral headroom above frozen v10",
        "validation_target_usage": "oracle only; never deployable",
        "alternating_iterations": alternating_iterations,
        "metrics": results,
        "evidence_level": "diagnostic_oracle",
    }
    if limit == 0:
        save_json(work_dir / ORACLE_SUMMARY_FILENAME, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return results
