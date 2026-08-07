from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .bounded_pas_predictor_pipeline import _v10_phase_scale
from .local_neural import nearest_training_neighbours
from .local_pipeline import _training_arrays
from .metrics import StreamingCompetitionMetrics
from .pipeline import _required_source_paths, save_json, utc_now
from .robust_map_pipeline import BASE_POWER_FILENAME, BASE_TARGET_FILENAME
from .transforms import (
    M_H,
    M_V,
    N_SC,
    N_UE,
    channel_to_grid_np,
    grid_to_channel_np,
    normalized_target_to_channel_np,
)


ATTRIBUTION_FILENAME = "headroom_attribution_v14.json"
REPORT_FILENAME = "headroom_attribution_v14_report.json"
GROUP_FILENAMES = {
    "reference": "headroom_attribution_v14_v10-reference.json",
    "oracle": "headroom_attribution_v14_oracle-components.json",
    "nearest": "headroom_attribution_v14_nearest-transfer.json",
    "shuffled": "headroom_attribution_v14_shuffled-transfer.json",
}
COMPONENTS = (
    "global-scale",
    "global-phase",
    "global-complex",
    "per-ue-complex",
    "delay4-complex",
    "shared-angle-shape",
    "per-ue-angle-shape",
    "shared-delay-shape",
    "per-ue-delay-shape",
)
DEGREES_OF_FREEDOM = {
    "global-scale": 1,
    "global-phase": 1,
    "global-complex": 2,
    "per-ue-complex": 2 * N_UE,
    "delay4-complex": 8,
    "shared-angle-shape": M_V * M_H - 1,
    "per-ue-angle-shape": M_V * M_H * N_UE - 1,
    "shared-delay-shape": 23,
    "per-ue-delay-shape": 24 * N_UE - 1,
}
COMPLEX_MAGNITUDE_BOUNDS = (0.1, 2.0)
SHAPE_MASK_BOUNDS = (0.9, 1.1)


def _clip_complex_magnitude(
    coefficient: np.ndarray,
    bounds: tuple[float, float] = COMPLEX_MAGNITUDE_BOUNDS,
) -> np.ndarray:
    coefficient = np.asarray(coefficient, dtype=np.complex128)
    magnitude = np.abs(coefficient)
    phase = np.ones_like(coefficient)
    valid = magnitude > 1e-30
    phase[valid] = coefficient[valid] / magnitude[valid]
    return (phase * np.clip(magnitude, *bounds)).astype(np.complex64)


def _optimal_complex_coefficient(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    reduce_axes: tuple[int, ...],
    unit_modulus: bool = False,
) -> np.ndarray:
    correlation = np.sum(
        np.conj(prediction) * target,
        axis=reduce_axes,
        keepdims=True,
        dtype=np.complex128,
    )
    if unit_modulus:
        magnitude = np.abs(correlation)
        coefficient = np.ones_like(correlation)
        valid = magnitude > 1e-30
        coefficient[valid] = correlation[valid] / magnitude[valid]
        return coefficient.astype(np.complex64)
    denominator = np.sum(
        np.abs(prediction) ** 2,
        axis=reduce_axes,
        keepdims=True,
        dtype=np.float64,
    )
    coefficient = np.ones_like(correlation)
    valid = denominator > 1e-30
    coefficient[valid] = correlation[valid] / denominator[valid]
    return _clip_complex_magnitude(coefficient)


def _optimal_positive_scale(
    prediction: np.ndarray, target: np.ndarray
) -> np.ndarray:
    numerator = np.real(
        np.sum(
            np.conj(prediction) * target,
            axis=(1, 2, 3),
            dtype=np.complex128,
        )
    )
    denominator = np.sum(
        np.abs(prediction) ** 2, axis=(1, 2, 3), dtype=np.float64
    )
    scale = np.ones(len(prediction), dtype=np.float64)
    valid = denominator > 1e-30
    scale[valid] = numerator[valid] / denominator[valid]
    return np.clip(scale, *COMPLEX_MAGNITUDE_BOUNDS).astype(np.float32)[:, None]


def _bounded_power_ratio(
    prediction_power: np.ndarray, target_power: np.ndarray
) -> np.ndarray:
    ratio = np.ones_like(prediction_power, dtype=np.float64)
    valid = prediction_power > 1e-30
    ratio[valid] = np.sqrt(
        np.maximum(target_power[valid], 0.0) / prediction_power[valid]
    )
    return np.clip(ratio, *SHAPE_MASK_BOUNDS).astype(np.float32)


def _energy_neutral_mask(
    raw_mask: np.ndarray,
    prediction_power: np.ndarray,
    *,
    reduce_axes: tuple[int, ...],
) -> np.ndarray:
    raw = np.asarray(raw_mask, dtype=np.float64)
    power = np.asarray(prediction_power, dtype=np.float64)
    total = np.sum(power, axis=reduce_axes, keepdims=True, dtype=np.float64)
    weighted = np.sum(
        power * raw**2, axis=reduce_axes, keepdims=True, dtype=np.float64
    )
    scale = np.ones_like(total)
    valid = (total > 1e-30) & (weighted > 1e-30)
    scale[valid] = np.sqrt(total[valid] / weighted[valid])
    return (raw * scale).astype(np.float32)


def _delay_groups(delay_indices: np.ndarray) -> tuple[np.ndarray, ...]:
    groups = tuple(
        np.asarray(group, dtype=np.int64)
        for group in np.array_split(np.asarray(delay_indices, dtype=np.int64), 4)
    )
    if any(len(group) == 0 for group in groups):
        raise ValueError("four delay groups require at least four retained delays")
    return groups


def _extract_descriptors(
    prediction: np.ndarray,
    target: np.ndarray,
    delay_indices: np.ndarray,
) -> dict[str, np.ndarray]:
    batch = len(prediction)
    global_phase = _optimal_complex_coefficient(
        prediction,
        target,
        reduce_axes=(1, 2, 3),
        unit_modulus=True,
    ).reshape(batch, 1)
    global_complex = _optimal_complex_coefficient(
        prediction, target, reduce_axes=(1, 2, 3)
    ).reshape(batch, 1)
    per_ue = _optimal_complex_coefficient(
        prediction, target, reduce_axes=(1, 3)
    ).reshape(batch, N_UE)

    pred_grid = channel_to_grid_np(prediction)
    target_grid = channel_to_grid_np(target)
    pred_delay = np.fft.ifft(pred_grid, axis=-1, norm="ortho")
    target_delay = np.fft.ifft(target_grid, axis=-1, norm="ortho")
    delay4 = np.empty((batch, 4), dtype=np.complex64)
    for group_index, indices in enumerate(_delay_groups(delay_indices)):
        coefficient = _optimal_complex_coefficient(
            pred_delay[..., indices],
            target_delay[..., indices],
            reduce_axes=(1, 2, 3, 4, 5),
        )
        delay4[:, group_index] = coefficient.reshape(batch)

    pred_angle = np.fft.fft2(pred_grid, axes=(2, 3), norm="ortho")
    target_angle = np.fft.fft2(target_grid, axes=(2, 3), norm="ortho")
    pred_angle_shared = np.sum(
        np.abs(pred_angle) ** 2, axis=(1, 4, 5), dtype=np.float64
    )
    target_angle_shared = np.sum(
        np.abs(target_angle) ** 2, axis=(1, 4, 5), dtype=np.float64
    )
    shared_angle = _bounded_power_ratio(
        pred_angle_shared, target_angle_shared
    )
    pred_angle_ue = np.sum(
        np.abs(pred_angle) ** 2, axis=(1, 5), dtype=np.float64
    )
    target_angle_ue = np.sum(
        np.abs(target_angle) ** 2, axis=(1, 5), dtype=np.float64
    )
    per_ue_angle = _bounded_power_ratio(pred_angle_ue, target_angle_ue)

    selected_pred_delay = pred_delay[..., delay_indices]
    selected_target_delay = target_delay[..., delay_indices]
    pred_delay_shared = np.sum(
        np.abs(selected_pred_delay) ** 2,
        axis=(1, 2, 3, 4),
        dtype=np.float64,
    )
    target_delay_shared = np.sum(
        np.abs(selected_target_delay) ** 2,
        axis=(1, 2, 3, 4),
        dtype=np.float64,
    )
    shared_delay = _bounded_power_ratio(
        pred_delay_shared, target_delay_shared
    )
    pred_delay_ue = np.sum(
        np.abs(selected_pred_delay) ** 2,
        axis=(1, 2, 3),
        dtype=np.float64,
    )
    target_delay_ue = np.sum(
        np.abs(selected_target_delay) ** 2,
        axis=(1, 2, 3),
        dtype=np.float64,
    )
    per_ue_delay = _bounded_power_ratio(pred_delay_ue, target_delay_ue)

    return {
        "global-scale": _optimal_positive_scale(prediction, target),
        "global-phase": global_phase,
        "global-complex": global_complex,
        "per-ue-complex": per_ue,
        "delay4-complex": delay4,
        "shared-angle-shape": shared_angle,
        "per-ue-angle-shape": per_ue_angle,
        "shared-delay-shape": shared_delay,
        "per-ue-delay-shape": per_ue_delay,
    }


def _apply_descriptor(
    component: str,
    prediction: np.ndarray,
    descriptor: np.ndarray,
    delay_indices: np.ndarray,
) -> np.ndarray:
    if component == "global-scale":
        return (
            prediction
            * np.asarray(descriptor, dtype=np.float32).reshape(-1, 1, 1, 1)
        ).astype(np.complex64)
    if component in ("global-phase", "global-complex"):
        return (
            prediction
            * np.asarray(descriptor, dtype=np.complex64).reshape(-1, 1, 1, 1)
        ).astype(np.complex64)
    if component == "per-ue-complex":
        return (
            prediction
            * np.asarray(descriptor, dtype=np.complex64).reshape(
                -1, 1, N_UE, 1
            )
        ).astype(np.complex64)

    grid = channel_to_grid_np(prediction)
    if component == "delay4-complex":
        delay = np.fft.ifft(grid, axis=-1, norm="ortho")
        corrected = delay.copy()
        value = np.asarray(descriptor, dtype=np.complex64).reshape(-1, 4)
        for group_index, indices in enumerate(_delay_groups(delay_indices)):
            corrected[..., indices] *= value[:, group_index].reshape(
                -1, 1, 1, 1, 1, 1
            )
        return grid_to_channel_np(
            np.fft.fft(corrected, axis=-1, norm="ortho")
        ).astype(np.complex64)

    if component in ("shared-angle-shape", "per-ue-angle-shape"):
        angle = np.fft.fft2(grid, axes=(2, 3), norm="ortho")
        if component == "shared-angle-shape":
            raw = np.asarray(descriptor, dtype=np.float32).reshape(
                -1, M_V, M_H
            )
            power = np.sum(
                np.abs(angle) ** 2, axis=(1, 4, 5), dtype=np.float64
            )
            effective = _energy_neutral_mask(
                raw, power, reduce_axes=(1, 2)
            )
            corrected_angle = angle * effective[:, None, :, :, None, None]
        else:
            raw = np.asarray(descriptor, dtype=np.float32).reshape(
                -1, M_V, M_H, N_UE
            )
            power = np.sum(
                np.abs(angle) ** 2, axis=(1, 5), dtype=np.float64
            )
            effective = _energy_neutral_mask(
                raw, power, reduce_axes=(1, 2, 3)
            )
            corrected_angle = angle * effective[:, None, :, :, :, None]
        corrected_grid = np.fft.ifft2(
            corrected_angle, axes=(2, 3), norm="ortho"
        )
        return grid_to_channel_np(corrected_grid).astype(np.complex64)

    if component in ("shared-delay-shape", "per-ue-delay-shape"):
        delay = np.fft.ifft(grid, axis=-1, norm="ortho")
        corrected_delay = delay.copy()
        selected = delay[..., delay_indices]
        if component == "shared-delay-shape":
            raw = np.asarray(descriptor, dtype=np.float32).reshape(
                -1, len(delay_indices)
            )
            power = np.sum(
                np.abs(selected) ** 2,
                axis=(1, 2, 3, 4),
                dtype=np.float64,
            )
            effective = _energy_neutral_mask(
                raw, power, reduce_axes=(1,)
            )
            corrected_delay[..., delay_indices] = (
                selected
                * effective.reshape(-1, 1, 1, 1, 1, len(delay_indices))
            )
        else:
            raw = np.asarray(descriptor, dtype=np.float32).reshape(
                -1, N_UE, len(delay_indices)
            )
            power = np.sum(
                np.abs(selected) ** 2,
                axis=(1, 2, 3),
                dtype=np.float64,
            )
            effective = _energy_neutral_mask(
                raw, power, reduce_axes=(1, 2)
            )
            corrected_delay[..., delay_indices] = (
                selected
                * effective.reshape(
                    -1, 1, 1, 1, N_UE, len(delay_indices)
                )
            )
        corrected_grid = np.fft.fft(
            corrected_delay, axis=-1, norm="ortho"
        )
        return grid_to_channel_np(corrected_grid).astype(np.complex64)
    raise ValueError(f"unknown attribution component: {component}")


def _energy_ratio(
    prediction: np.ndarray, corrected: np.ndarray
) -> np.ndarray:
    before = np.sum(
        np.abs(prediction) ** 2, axis=(1, 2, 3), dtype=np.float64
    )
    after = np.sum(
        np.abs(corrected) ** 2, axis=(1, 2, 3), dtype=np.float64
    )
    return np.divide(
        after,
        before,
        out=np.ones_like(after),
        where=before > 1e-30,
    )


def _v10_predictions(
    rows: np.ndarray,
    base_targets: np.ndarray,
    base_power: np.ndarray,
    delay_indices: np.ndarray,
    phase: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    prediction = normalized_target_to_channel_np(
        np.asarray(base_targets[rows], dtype=np.float32),
        np.asarray(base_power[rows], dtype=np.float32),
        delay_indices,
    )
    return (
        prediction
        * phase[:, None, None, None]
        * scale[:, None, None, None]
    ).astype(np.complex64)


def _true_channels(
    channels: np.ndarray,
    original_indices: np.ndarray,
    rows: np.ndarray,
) -> np.ndarray:
    return np.stack(
        [
            np.asarray(channels[int(original_indices[int(row)])])
            for row in rows
        ]
    ).astype(np.complex64)


def _training_descriptors(
    *,
    descriptor_rows: np.ndarray,
    batch_size: int,
    base_targets: np.ndarray,
    base_power: np.ndarray,
    delay_indices: np.ndarray,
    phase: np.ndarray,
    scale: np.ndarray,
    channels: np.ndarray,
    original_indices: np.ndarray,
) -> dict[str, np.ndarray]:
    chunks: dict[str, list[np.ndarray]] = {
        component: [] for component in COMPONENTS
    }
    for start in range(0, len(descriptor_rows), batch_size):
        stop = min(len(descriptor_rows), start + batch_size)
        rows = descriptor_rows[start:stop]
        prediction = _v10_predictions(
            rows,
            base_targets,
            base_power,
            delay_indices,
            phase[start:stop],
            scale[start:stop],
        )
        target = _true_channels(channels, original_indices, rows)
        batch_descriptors = _extract_descriptors(
            prediction, target, delay_indices
        )
        for component in COMPONENTS:
            chunks[component].append(batch_descriptors[component])
        print(
            f"derive training correction descriptors "
            f"{stop}/{len(descriptor_rows)}",
            flush=True,
        )
    return {
        component: np.concatenate(chunks[component], axis=0)
        for component in COMPONENTS
    }


def evaluate_headroom_attribution(
    work_dir: Path,
    *,
    batch_size: int,
    limit: int,
    max_train_samples: int,
    seed: int,
) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    formal = limit == 0 and max_train_samples == 0
    outputs = [
        work_dir / ATTRIBUTION_FILENAME,
        *(work_dir / filename for filename in GROUP_FILENAMES.values()),
    ]
    if formal:
        existing = [str(path) for path in outputs if path.exists()]
        if existing:
            raise FileExistsError(f"refusing to overwrite {existing}")
    manifest, split, positions, _, _, delay_indices = _training_arrays(work_dir)
    all_train_rows = np.asarray(split["train_indices"], dtype=np.int64)
    full_validation_rows = np.asarray(split["val_indices"], dtype=np.int64)
    validation_rows = (
        full_validation_rows[:limit] if limit > 0 else full_validation_rows
    )
    if max_train_samples > 0:
        if max_train_samples < 4 or max_train_samples > len(all_train_rows):
            raise ValueError(
                "max_train_samples must be 0 or between 4 and train size"
            )
        descriptor_rows = np.sort(
            np.random.default_rng(seed).choice(
                all_train_rows, size=max_train_samples, replace=False
            )
        )
    else:
        descriptor_rows = all_train_rows

    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    train_phase, train_scale, _ = _v10_phase_scale(
        work_dir,
        positions,
        all_train_rows,
        descriptor_rows,
        bs_position,
        exclude_same_index=True,
    )
    validation_phase, validation_scale, _ = _v10_phase_scale(
        work_dir,
        positions,
        all_train_rows,
        validation_rows,
        bs_position,
        exclude_same_index=False,
    )
    nearest, nearest_distances = nearest_training_neighbours(
        positions,
        validation_rows,
        descriptor_rows,
        1,
        exclude_same_index=False,
    )
    descriptor_lookup = np.full(len(positions), -1, dtype=np.int64)
    descriptor_lookup[descriptor_rows] = np.arange(len(descriptor_rows))
    nearest_offsets = descriptor_lookup[nearest[:, 0]]
    if np.any(nearest_offsets < 0):
        raise RuntimeError("nearest descriptor row is missing")
    permutation = np.random.default_rng(seed + 1).permutation(
        len(descriptor_rows)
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
    training_descriptors = _training_descriptors(
        descriptor_rows=descriptor_rows,
        batch_size=batch_size,
        base_targets=base_targets,
        base_power=base_power,
        delay_indices=delay_indices,
        phase=train_phase,
        scale=train_scale,
        channels=channels,
        original_indices=original_indices,
    )
    method_names = ["v10-reference"]
    method_names.extend(
        f"{component}-{variant}"
        for component in COMPONENTS
        for variant in ("oracle", "nearest", "shuffled")
    )
    metrics = {
        method: StreamingCompetitionMetrics() for method in method_names
    }
    energy_ratios: dict[str, list[np.ndarray]] = {
        method: [] for method in method_names
    }

    for start in range(0, len(validation_rows), batch_size):
        stop = min(len(validation_rows), start + batch_size)
        rows = validation_rows[start:stop]
        prediction = _v10_predictions(
            rows,
            base_targets,
            base_power,
            delay_indices,
            validation_phase[start:stop],
            validation_scale[start:stop],
        )
        target = _true_channels(channels, original_indices, rows)
        metrics["v10-reference"].update(target, prediction)
        energy_ratios["v10-reference"].append(
            np.ones(len(rows), dtype=np.float64)
        )
        oracle_descriptors = _extract_descriptors(
            prediction, target, delay_indices
        )
        nearest_rows = nearest_offsets[start:stop]
        shuffled_rows = permutation[nearest_rows]
        for component in COMPONENTS:
            descriptors = {
                "oracle": oracle_descriptors[component],
                "nearest": training_descriptors[component][nearest_rows],
                "shuffled": training_descriptors[component][shuffled_rows],
            }
            for variant, descriptor in descriptors.items():
                method = f"{component}-{variant}"
                corrected = _apply_descriptor(
                    component, prediction, descriptor, delay_indices
                )
                metrics[method].update(target, corrected)
                energy_ratios[method].append(
                    _energy_ratio(prediction, corrected)
                )
        print(
            f"evaluate v14 attribution {stop}/{len(validation_rows)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    results: dict[str, dict[str, Any]] = {}
    for method in method_names:
        result = metrics[method].compute()
        ratios = np.concatenate(energy_ratios[method])
        if method == "v10-reference":
            component = "none"
            variant = "reference"
            target_usage = "evaluation only"
            degrees = 0
        else:
            component, variant = method.rsplit("-", 1)
            target_usage = (
                "same-position validation target; diagnostic oracle only"
                if variant == "oracle"
                else "training targets derive descriptors; validation target evaluation only"
            )
            degrees = DEGREES_OF_FREEDOM[component]
        result.update(
            {
                "method": f"headroom-attribution-v14-{method}",
                "component": component,
                "variant": variant,
                "degrees_of_freedom_per_position": degrees,
                "validation_target_usage": target_usage,
                "prediction_energy_ratio_mean": float(np.mean(ratios)),
                "prediction_energy_ratio_min": float(np.min(ratios)),
                "prediction_energy_ratio_max": float(np.max(ratios)),
                "evidence_level": (
                    "diagnostic_oracle"
                    if variant == "oracle"
                    else "exploratory_single_split"
                ),
            }
        )
        results[method] = result

    attribution = {
        "completed_at": utc_now(),
        "research_question": "which frozen-v10 correction has both headroom and nearest-position predictability",
        "formal_run": formal,
        "train_samples_available": int(len(all_train_rows)),
        "training_descriptor_samples": int(len(descriptor_rows)),
        "validation_samples": int(len(validation_rows)),
        "seed": seed,
        "complex_magnitude_bounds": list(COMPLEX_MAGNITUDE_BOUNDS),
        "shape_raw_mask_bounds": list(SHAPE_MASK_BOUNDS),
        "shape_energy_constraint": "preserve each v10 prediction's total energy",
        "delay_groups": [
            group.tolist() for group in _delay_groups(delay_indices)
        ],
        "nearest_distance": {
            "mean": float(np.mean(nearest_distances[:, 0])),
            "median": float(np.median(nearest_distances[:, 0])),
            "q90": float(np.quantile(nearest_distances[:, 0], 0.9)),
        },
        "metrics": results,
        "outer_validation_target_usage": "oracle construction and final evaluation only; never used to derive transferable descriptors",
        "elapsed_seconds": time.time() - started,
        "evidence_level": "exploratory_post_hoc_single_outer_split",
    }
    if formal:
        save_json(work_dir / ATTRIBUTION_FILENAME, attribution)
        save_json(
            work_dir / GROUP_FILENAMES["reference"],
            {"v10-reference": results["v10-reference"]},
        )
        for variant in ("oracle", "nearest", "shuffled"):
            save_json(
                work_dir / GROUP_FILENAMES[variant],
                {
                    component: results[f"{component}-{variant}"]
                    for component in COMPONENTS
                },
            )
    print(json.dumps(attribution, ensure_ascii=False, indent=2))
    return attribution


def report_headroom_attribution(work_dir: Path) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    source = work_dir / ATTRIBUTION_FILENAME
    output = work_dir / REPORT_FILENAME
    if not source.exists():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    attribution = json.loads(source.read_text(encoding="utf-8"))
    metrics = attribution["metrics"]
    baseline = metrics["v10-reference"]
    baseline_score = float(baseline["composite_score"])
    rows = []
    for component in COMPONENTS:
        oracle = metrics[f"{component}-oracle"]
        nearest = metrics[f"{component}-nearest"]
        shuffled = metrics[f"{component}-shuffled"]
        oracle_gain = float(oracle["composite_score"]) - baseline_score
        nearest_gain = float(nearest["composite_score"]) - baseline_score
        shuffled_gain = float(shuffled["composite_score"]) - baseline_score
        realized_fraction = (
            nearest_gain / oracle_gain if oracle_gain > 1e-12 else None
        )
        checks = {
            "oracle_gain_at_least_0p005": oracle_gain >= 0.005,
            "nearest_gain_at_least_0p001": nearest_gain >= 0.001,
            "realizes_at_least_20_percent": realized_fraction is not None
            and realized_fraction >= 0.2,
            "beats_shuffled_by_0p0003": nearest_gain
            >= shuffled_gain + 0.0003,
            "q90_no_more_than_5_percent_worse": float(
                nearest["position_NMSE_q90"]
            )
            <= float(baseline["position_NMSE_q90"]) * 1.05,
        }
        rows.append(
            {
                "component": component,
                "degrees_of_freedom_per_position": DEGREES_OF_FREEDOM[
                    component
                ],
                "oracle_gain": oracle_gain,
                "nearest_gain": nearest_gain,
                "shuffled_gain": shuffled_gain,
                "realized_fraction": realized_fraction,
                "nearest_metric_deltas": {
                    "PAS": float(nearest["C1_PAS_cosine"])
                    - float(baseline["C1_PAS_cosine"]),
                    "PDP": float(nearest["C2_PDP_cosine"])
                    - float(baseline["C2_PDP_cosine"]),
                    "NMSE": float(nearest["C3_global_NMSE"])
                    - float(baseline["C3_global_NMSE"]),
                    "q90_NMSE": float(nearest["position_NMSE_q90"])
                    - float(baseline["position_NMSE_q90"]),
                },
                "checks": checks,
                "eligible_for_modelling": all(checks.values()),
            }
        )
    eligible = sorted(
        (row for row in rows if row["eligible_for_modelling"]),
        key=lambda row: row["nearest_gain"],
        reverse=True,
    )
    oracle_rank = sorted(
        rows, key=lambda row: row["oracle_gain"], reverse=True
    )
    nearest_rank = sorted(
        rows, key=lambda row: row["nearest_gain"], reverse=True
    )
    report = {
        "completed_at": utc_now(),
        "decision": (
            "model_highest_ranked_eligible_component"
            if eligible
            else "no_component_passed_predictability_gate"
        ),
        "recommended_component": (
            eligible[0]["component"] if eligible else None
        ),
        "eligible_components": [
            row["component"] for row in eligible
        ],
        "largest_oracle_headroom": oracle_rank[0]["component"],
        "largest_nearest_transfer_gain": nearest_rank[0]["component"],
        "baseline_metrics": baseline,
        "component_attribution": rows,
        "evidence_level": "exploratory_post_hoc_single_outer_split",
        "next_decision": "train only the recommended component in a new contract; otherwise stop these correction families",
    }
    save_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report
