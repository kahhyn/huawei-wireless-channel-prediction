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
from .spectral_oracle_pipeline import _v10_phase_and_scale
from .transforms import channel_to_grid_np, grid_to_channel_np, normalized_target_to_channel_np


SUMMARY_FILENAME = "bounded_pas_oracle_v11d.json"
STRENGTHS = (0.0, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)
BOUNDS = ((0.9, 1.1), (0.8, 1.25), (0.7, 1.3))


def _number_tag(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def _partial_pas_projection(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    strength: float,
    multiplier_bounds: tuple[float, float] | None = None,
    eps: float = 1e-20,
) -> tuple[np.ndarray, dict[str, float]]:
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    pred_grid = channel_to_grid_np(prediction)
    target_grid = channel_to_grid_np(target)
    pred_angle = np.fft.fft2(pred_grid, axes=(-4, -3), norm="ortho")
    target_angle = np.fft.fft2(target_grid, axes=(-4, -3), norm="ortho")
    pred_power = np.sum(np.abs(pred_angle) ** 2, axis=-5, keepdims=True)
    target_power = np.sum(np.abs(target_angle) ** 2, axis=-5, keepdims=True)
    full_multiplier = np.sqrt(
        np.divide(
            target_power,
            pred_power,
            out=np.ones_like(target_power, dtype=np.float64),
            where=pred_power > eps,
        )
    )
    log_multiplier = np.log(np.maximum(full_multiplier, 1e-12))
    multiplier = np.exp(strength * log_multiplier)
    if multiplier_bounds is not None:
        multiplier = np.clip(multiplier, *multiplier_bounds)
    elif strength > 0:
        # The unbounded oracle must hit exact zero when the target PAS vector
        # is zero.  A tiny positive residual changes the metric convention.
        multiplier = np.where(target_power <= eps, 0.0, multiplier)
    corrected = pred_angle * multiplier
    zero_group = np.squeeze(pred_power <= eps, axis=-5)
    if np.any(zero_group) and strength > 0:
        # Clear both polarizations first.  Leaving a sub-threshold residual in
        # the second polarization changes the metric's exact zero-vector case.
        corrected = np.where(np.expand_dims(zero_group, axis=-5), 0.0, corrected)
        target_amplitude = np.sqrt(np.squeeze(target_power, axis=-5))
        first = corrected[..., 0, :, :, :, :]
        corrected[..., 0, :, :, :, :] = np.where(
            zero_group, np.sqrt(strength) * target_amplitude, first
        )
    corrected_grid = np.fft.ifft2(corrected, axes=(-4, -3), norm="ortho")
    stats = {
        "multiplier_mean": float(np.mean(multiplier)),
        "multiplier_q01": float(np.quantile(multiplier, 0.01)),
        "multiplier_q99": float(np.quantile(multiplier, 0.99)),
        "multiplier_min": float(np.min(multiplier)),
        "multiplier_max": float(np.max(multiplier)),
    }
    return grid_to_channel_np(corrected_grid).astype(np.complex64), stats


def evaluate_bounded_pas_oracle_curve(
    work_dir: Path,
    *,
    batch_size: int,
    limit: int,
    nmse_ceiling: float,
    minimum_score_gain: float,
) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    manifest, split, positions, _, _, delay_indices = _training_arrays(work_dir)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    if limit > 0:
        val_indices = val_indices[:limit]
    strength_names = {
        strength: f"strength-{_number_tag(strength)}" for strength in STRENGTHS
    }
    bounded_names = {
        bounds: f"bounded-{_number_tag(bounds[0])}-{_number_tag(bounds[1])}"
        for bounds in BOUNDS
    }
    names = [*strength_names.values(), *bounded_names.values()]
    outputs = [
        work_dir / f"metrics_bounded-pas-oracle-v11d-{name}.json" for name in names
    ]
    if limit == 0:
        existing = [str(path) for path in outputs if path.exists()]
        if existing:
            raise FileExistsError(f"v11d metric artifacts already exist: {existing}")
        if (work_dir / SUMMARY_FILENAME).exists():
            raise FileExistsError(f"{SUMMARY_FILENAME} already exists")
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
    stat_sums = {
        name: {
            key: 0.0
            for key in (
                "multiplier_mean",
                "multiplier_q01",
                "multiplier_q99",
                "multiplier_min",
                "multiplier_max",
            )
        }
        for name in names
    }
    stat_counts = {name: 0 for name in names}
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
        variants: dict[str, tuple[np.ndarray, dict[str, float]]] = {}
        for strength, name in strength_names.items():
            variants[name] = _partial_pas_projection(
                prediction, target, strength=strength
            )
        for bounds, name in bounded_names.items():
            variants[name] = _partial_pas_projection(
                prediction,
                target,
                strength=1.0,
                multiplier_bounds=bounds,
            )
        for name, (value, stats) in variants.items():
            metric_sets[name].update(target, value)
            count = len(query)
            for key, stat in stats.items():
                stat_sums[name][key] += stat * count
            stat_counts[name] += count
        print(
            f"evaluate bounded PAS curve {stop}/{len(val_indices)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    results: dict[str, dict[str, Any]] = {}
    for name, metrics in metric_sets.items():
        result = metrics.compute()
        count = max(stat_counts[name], 1)
        result.update(
            {
                "method": f"bounded-pas-oracle-v11d-{name}",
                "completed_at": utc_now(),
                "validation_indices_count": int(len(val_indices)),
                "base_model": "confidence-scale-v10-pointcloud-ridge-scale",
                **{key: value / count for key, value in stat_sums[name].items()},
                "validation_target_usage": "diagnostic PAS oracle construction and evaluation",
                "deployable": False,
                "evidence_level": "diagnostic_oracle",
                "elapsed_seconds": time.time() - started,
            }
        )
        if limit == 0:
            save_json(work_dir / f"metrics_{result['method']}.json", result)
        results[name] = result
    reference = results[strength_names[0.0]]
    eligible = []
    for name, result in results.items():
        gain = float(result["composite_score"] - reference["composite_score"])
        if result["C3_global_NMSE"] <= nmse_ceiling and gain >= minimum_score_gain:
            eligible.append(
                {
                    "name": name,
                    "composite_score": result["composite_score"],
                    "score_gain": gain,
                    "global_nmse": result["C3_global_NMSE"],
                    "pas_cosine": result["C1_PAS_cosine"],
                    "pdp_cosine": result["C2_PDP_cosine"],
                }
            )
    eligible.sort(key=lambda value: value["composite_score"], reverse=True)
    summary = {
        "completed_at": utc_now(),
        "research_question": "safe partial PAS headroom above frozen v10",
        "predeclared_nmse_ceiling": nmse_ceiling,
        "predeclared_minimum_score_gain": minimum_score_gain,
        "eligible_variants": eligible,
        "metrics": results,
        "validation_target_usage": "diagnostic oracle only; never deployable",
        "evidence_level": "diagnostic_oracle",
    }
    if limit == 0:
        save_json(work_dir / SUMMARY_FILENAME, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
