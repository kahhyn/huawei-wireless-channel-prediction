from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .global_phase_pipeline import (
    PHASE_CHECKPOINT_FILENAME,
    PHASE_TARGET_FILENAME,
    _blend_phase,
    _fit_radial_phase,
    _phase_geometry_features,
    _phase_score,
    _predict_radial,
)
from .local_neural import nearest_training_neighbours
from .local_pipeline import _training_arrays
from .metrics import StreamingCompetitionMetrics
from .pipeline import _required_source_paths, save_json, utc_now
from .robust_map_pipeline import BASE_POWER_FILENAME, BASE_TARGET_FILENAME
from .transforms import normalized_target_to_channel_np


POINTCLOUD_FEATURE_FILENAME = "pointcloud_geometry_v9.npz"
POINTCLOUD_SUMMARY_FILENAME = "pointcloud_geometry_v9.json"
GATE_CALIBRATION_FILENAME = "pointcloud_phase_gate_v9.json"
GATE_MODEL_FILENAME = "pointcloud_phase_gate_v9.npz"


FEATURE_NAMES = [
    "los_min_clearance",
    "los_fraction_lt_0p3",
    "los_fraction_lt_0p5",
    "los_fraction_lt_1p0",
    "los_obstructed_0p5",
    "los_first_obstruction_fraction",
    "nearest_wall_distance",
    "wall_points_within_5m",
    "wall_points_within_10m",
    "reflection_min_excess",
    "reflection_best_specularity",
]


def _read_binary_pointcloud(path: Path) -> tuple[np.memmap, str]:
    with path.open("rb") as stream:
        header = b""
        vertex_count = None
        while not header.endswith(b"end_header\n"):
            line = stream.readline()
            if not line:
                raise ValueError("PLY header is incomplete")
            header += line
            if line.startswith(b"element vertex "):
                vertex_count = int(line.split()[-1])
    text = header.decode("ascii")
    required = [
        "format binary_little_endian 1.0",
        "property double x",
        "property double y",
        "property double z",
        "property double nx",
        "property double ny",
        "property double nz",
    ]
    if vertex_count is None or not all(item in text for item in required):
        raise ValueError("unexpected point-cloud PLY schema")
    array = np.memmap(
        path,
        dtype="<f8",
        mode="r",
        offset=len(header),
        shape=(vertex_count, 6),
    )
    return array, text


def prepare_pointcloud_geometry(
    work_dir: Path,
    *,
    pointcloud_path: Path,
    line_step: float,
    obstruction_threshold: float,
    wall_normal_z_threshold: float,
) -> dict[str, Any]:
    from scipy.spatial import cKDTree

    work_dir = work_dir.resolve()
    pointcloud_path = pointcloud_path.resolve()
    outputs = [POINTCLOUD_FEATURE_FILENAME, POINTCLOUD_SUMMARY_FILENAME]
    existing = [name for name in outputs if (work_dir / name).exists()]
    if existing:
        raise FileExistsError(f"point-cloud geometry artifacts already exist: {existing}")
    manifest, _, positions, _, _, _ = _training_arrays(work_dir)
    cloud, header = _read_binary_pointcloud(pointcloud_path)
    xyz = np.ascontiguousarray(cloud[:, :3], dtype=np.float64)
    normals = np.ascontiguousarray(cloud[:, 3:6], dtype=np.float32)
    if not np.isfinite(xyz).all() or not np.isfinite(normals).all():
        raise ValueError("point cloud contains NaN or Inf")
    tree = cKDTree(xyz, leafsize=32)
    wall_mask = np.abs(normals[:, 2]) < wall_normal_z_threshold
    wall_xyz = xyz[wall_mask]
    wall_normals = normals[wall_mask]
    wall_tree = cKDTree(wall_xyz, leafsize=32)
    bs = np.asarray(manifest["bs_position"], dtype=np.float64)
    features = np.zeros((len(positions), len(FEATURE_NAMES)), dtype=np.float32)
    started = time.time()
    for row, receiver_value in enumerate(positions):
        receiver = np.asarray(receiver_value, dtype=np.float64)
        vector = receiver - bs
        direct = float(np.linalg.norm(vector))
        margin_bs = min(4.0, 0.2 * direct)
        margin_receiver = min(1.0, 0.1 * direct)
        count = max(
            2,
            int(np.ceil(max(direct - margin_bs - margin_receiver, 0.5) / line_step))
            + 1,
        )
        fractions = np.linspace(
            margin_bs / max(direct, 1e-9),
            1.0 - margin_receiver / max(direct, 1e-9),
            count,
        )
        samples = bs[None, :] + fractions[:, None] * vector[None, :]
        clearance, _ = tree.query(samples, k=1, workers=-1)
        hit = np.flatnonzero(clearance < obstruction_threshold)
        wall_distance, wall_index = wall_tree.query(
            receiver, k=min(256, len(wall_xyz)), workers=-1
        )
        wall_distance = np.atleast_1d(wall_distance)
        wall_index = np.atleast_1d(wall_index)
        wall_points = wall_xyz[wall_index]
        wall_point_normals = wall_normals[wall_index].astype(np.float64)
        to_bs = bs[None, :] - wall_points
        to_receiver = receiver[None, :] - wall_points
        distance_bs = np.linalg.norm(to_bs, axis=1)
        distance_receiver = np.linalg.norm(to_receiver, axis=1)
        bisector = to_bs / np.maximum(distance_bs[:, None], 1e-9)
        bisector += to_receiver / np.maximum(distance_receiver[:, None], 1e-9)
        bisector /= np.maximum(np.linalg.norm(bisector, axis=1, keepdims=True), 1e-9)
        specularity = np.abs(np.sum(bisector * wall_point_normals, axis=1))
        excess = distance_bs + distance_receiver - direct
        plausible = specularity > 0.85
        # Keep the geometry artifact finite.  When no candidate passes the crude
        # specularity screen, the largest nearby excess is a conservative sentinel.
        reflection_excess = (
            float(np.min(excess[plausible]))
            if np.any(plausible)
            else float(np.max(excess))
        )
        features[row] = np.asarray(
            [
                np.min(clearance),
                np.mean(clearance < 0.3),
                np.mean(clearance < 0.5),
                np.mean(clearance < 1.0),
                float(len(hit) > 0),
                float(fractions[hit[0]]) if len(hit) else 1.0,
                wall_distance[0],
                wall_tree.query_ball_point(receiver, 5.0, return_length=True),
                wall_tree.query_ball_point(receiver, 10.0, return_length=True),
                reflection_excess,
                np.max(specularity),
            ],
            dtype=np.float32,
        )
        if (row + 1) % 200 == 0 or row + 1 == len(positions):
            print(
                f"point-cloud geometry {row + 1}/{len(positions)} "
                f"elapsed={time.time() - started:.1f}s",
                flush=True,
            )
    np.savez(
        work_dir / POINTCLOUD_FEATURE_FILENAME,
        features=features,
        feature_names=np.asarray(FEATURE_NAMES),
    )
    result = {
        "completed_at": utc_now(),
        "pointcloud_path": str(pointcloud_path),
        "pointcloud_vertices": int(len(cloud)),
        "wall_vertices": int(np.sum(wall_mask)),
        "pointcloud_bounds": {
            "min": np.min(xyz, axis=0).tolist(),
            "max": np.max(xyz, axis=0).tolist(),
        },
        "position_count": int(len(positions)),
        "feature_names": FEATURE_NAMES,
        "line_step": line_step,
        "obstruction_threshold": obstruction_threshold,
        "wall_normal_z_threshold": wall_normal_z_threshold,
        "fit_scope": "target-independent geometry for all provided receiver positions",
        "elapsed_seconds": time.time() - started,
    }
    save_json(work_dir / POINTCLOUD_SUMMARY_FILENAME, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _fit_group_alphas(
    radial: np.ndarray,
    group: np.ndarray,
    target: np.ndarray,
    importance: np.ndarray,
) -> tuple[float, float, float]:
    best = (-float("inf"), 1.0, 1.0)
    grid = np.linspace(0.0, 1.0, 21)
    for alpha_false in grid:
        false_prediction = _blend_phase(radial[~group], float(alpha_false))
        for alpha_true in grid:
            prediction = np.empty_like(radial)
            prediction[~group] = false_prediction
            prediction[group] = _blend_phase(radial[group], float(alpha_true))
            score = _phase_score(prediction, target, importance)
            if score > best[0]:
                best = (score, float(alpha_false), float(alpha_true))
    return best[1], best[2], best[0]


def _apply_group_gate(
    radial: np.ndarray,
    group: np.ndarray,
    alpha_false: float,
    alpha_true: float,
) -> np.ndarray:
    prediction = np.empty_like(radial)
    prediction[~group] = _blend_phase(radial[~group], alpha_false)
    prediction[group] = _blend_phase(radial[group], alpha_true)
    return prediction


def _phase_nmse_components(
    targets: np.ndarray,
    base_targets: np.ndarray,
    true_log_rms: np.ndarray,
    base_log_rms: np.ndarray,
    indices: np.ndarray,
    *,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Return constants such that NMSE(phase) = offset - Re(conj(phase)*cross)."""
    dimension = int(targets.shape[1])
    complex_size = dimension // 2
    full_channel_size = 256 * 4 * 192
    offset = np.zeros(len(indices), dtype=np.float64)
    cross = np.zeros(len(indices), dtype=np.complex128)
    for start in range(0, len(indices), batch_size):
        stop = min(len(indices), start + batch_size)
        query = indices[start:stop]
        true = np.asarray(targets[query], dtype=np.float32)
        base = np.asarray(base_targets[query], dtype=np.float32)
        true_real, true_imag = true[:, :complex_size], true[:, complex_size:]
        base_real, base_imag = base[:, :complex_size], base[:, complex_size:]
        correlation = np.sum(
            base_real * true_real + base_imag * true_imag,
            axis=1,
            dtype=np.float64,
        ) + 1j * np.sum(
            base_real * true_imag - base_imag * true_real,
            axis=1,
            dtype=np.float64,
        )
        true_rms = np.power(10.0, np.asarray(true_log_rms[query], dtype=np.float64))
        pred_rms = np.power(10.0, np.asarray(base_log_rms[query], dtype=np.float64))
        true_energy = full_channel_size * true_rms**2
        pred_energy = np.sum(base * base, axis=1, dtype=np.float64) * pred_rms**2
        offset[start:stop] = 1.0 + pred_energy / np.maximum(true_energy, 1e-30)
        cross[start:stop] = (
            2.0 * correlation * pred_rms * true_rms / np.maximum(true_energy, 1e-30)
        )
    return offset, cross


def _phase_nmse(
    phase: np.ndarray, offset: np.ndarray, cross: np.ndarray
) -> np.ndarray:
    value = offset - np.real(np.conj(phase) * cross)
    return np.maximum(value, 0.0)


def _fit_group_alphas_nmse(
    radial: np.ndarray,
    group: np.ndarray,
    offset: np.ndarray,
    cross: np.ndarray,
) -> tuple[float, float, float, float]:
    best = (float("inf"), float("inf"), 1.0, 1.0)
    grid = np.linspace(0.0, 1.0, 21)
    for alpha_false in grid:
        false_prediction = _blend_phase(radial[~group], float(alpha_false))
        for alpha_true in grid:
            prediction = np.empty_like(radial)
            prediction[~group] = false_prediction
            prediction[group] = _blend_phase(radial[group], float(alpha_true))
            nmse = _phase_nmse(prediction, offset, cross)
            q90 = float(np.quantile(nmse, 0.9))
            mean = float(np.mean(nmse))
            if (q90, mean) < best[:2]:
                best = (q90, mean, float(alpha_false), float(alpha_true))
    return best[2], best[3], best[0], best[1]


def _candidate_rules(
    pointcloud: np.ndarray,
    basic: np.ndarray,
    fit_rows: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    point_rules: list[dict[str, Any]] = [
        {"name": "los_obstructed_0p5", "column": 4, "op": "gt", "threshold": 0.5}
    ]
    for column, name, op in [
        (0, "los_min_clearance", "lt"),
        (2, "los_fraction_lt_0p5", "gt"),
        (6, "nearest_wall_distance", "lt"),
        (7, "wall_points_within_5m", "gt"),
        (8, "wall_points_within_10m", "gt"),
    ]:
        values = pointcloud[fit_rows, column]
        values = values[np.isfinite(values)]
        for quantile in (0.25, 0.5, 0.75):
            point_rules.append(
                {
                    "name": f"{name}_q{int(100 * quantile)}",
                    "column": column,
                    "op": op,
                    "threshold": float(np.quantile(values, quantile)),
                }
            )
    basic_rules: list[dict[str, Any]] = []
    for column, name, op in [
        (0, "bs_range", "gt"),
        (1, "anchor_distance", "gt"),
        (2, "absolute_range_delta", "gt"),
    ]:
        values = basic[fit_rows, column]
        for quantile in (0.25, 0.5, 0.75):
            basic_rules.append(
                {
                    "name": f"{name}_q{int(100 * quantile)}",
                    "column": column,
                    "op": op,
                    "threshold": float(np.quantile(values, quantile)),
                }
            )
    return point_rules, basic_rules


def _rule_group(values: np.ndarray, rule: dict[str, Any]) -> np.ndarray:
    if rule["name"] == "no_gate":
        return np.zeros(len(values), dtype=bool)
    column = values[:, int(rule["column"])]
    if rule["op"] == "lt":
        return column < float(rule["threshold"])
    return column > float(rule["threshold"])


def _select_rule(
    rules: list[dict[str, Any]],
    values: np.ndarray,
    radial: np.ndarray,
    target: np.ndarray,
    importance: np.ndarray,
    fit_rows: np.ndarray,
    validation_rows: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trials = []
    best_score = -float("inf")
    best: dict[str, Any] | None = None
    for rule in rules:
        group = _rule_group(values, rule)
        alpha_false, alpha_true, fit_score = _fit_group_alphas(
            radial[fit_rows],
            group[fit_rows],
            target[fit_rows],
            importance[fit_rows],
        )
        validation_prediction = _apply_group_gate(
            radial[validation_rows],
            group[validation_rows],
            alpha_false,
            alpha_true,
        )
        validation_score = _phase_score(
            validation_prediction,
            target[validation_rows],
            importance[validation_rows],
        )
        trial = {
            **rule,
            "alpha_false": alpha_false,
            "alpha_true": alpha_true,
            "fit_score": fit_score,
            "inner_validation_score": validation_score,
        }
        trials.append(trial)
        if validation_score > best_score:
            best_score = validation_score
            best = trial
    assert best is not None
    return best, trials


def _select_rule_nmse(
    rules: list[dict[str, Any]],
    values: np.ndarray,
    radial: np.ndarray,
    offset: np.ndarray,
    cross: np.ndarray,
    fit_rows: np.ndarray,
    validation_rows: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trials = []
    best_q90 = float("inf")
    best_mean = float("inf")
    best: dict[str, Any] | None = None
    for rule in rules:
        group = _rule_group(values, rule)
        alpha_false, alpha_true, fit_q90, fit_mean = _fit_group_alphas_nmse(
            radial[fit_rows],
            group[fit_rows],
            offset[fit_rows],
            cross[fit_rows],
        )
        validation_prediction = _apply_group_gate(
            radial[validation_rows],
            group[validation_rows],
            alpha_false,
            alpha_true,
        )
        validation_nmse = _phase_nmse(
            validation_prediction, offset[validation_rows], cross[validation_rows]
        )
        validation_q90 = float(np.quantile(validation_nmse, 0.9))
        validation_mean = float(np.mean(validation_nmse))
        trial = {
            **rule,
            "alpha_false": alpha_false,
            "alpha_true": alpha_true,
            "fit_position_nmse_q90": fit_q90,
            "fit_position_nmse_mean": fit_mean,
            "inner_validation_position_nmse_q90": validation_q90,
            "inner_validation_position_nmse_mean": validation_mean,
        }
        trials.append(trial)
        if (validation_q90, validation_mean) < (best_q90, best_mean):
            best_q90, best_mean, best = validation_q90, validation_mean, trial
    assert best is not None
    return best, trials


def _basic_geometry(
    positions: np.ndarray,
    query_indices: np.ndarray,
    anchor_indices: np.ndarray,
    bs_position: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    _, range_delta = _phase_geometry_features(
        positions, query_indices, anchor_indices, bs_position
    )
    query = np.asarray(positions[query_indices], dtype=np.float64)
    anchor = np.asarray(positions[anchor_indices], dtype=np.float64)
    values = np.stack(
        [
            np.linalg.norm(query - bs_position.reshape(1, 3), axis=1),
            np.linalg.norm(query - anchor, axis=1),
            np.abs(range_delta),
        ],
        axis=1,
    ).astype(np.float32)
    return values, range_delta


def _with_no_gate_fallback(
    selected: dict[str, Any],
    trials: list[dict[str, Any]],
    radial: np.ndarray,
    target: np.ndarray,
    importance: np.ndarray,
    fit_rows: np.ndarray,
    validation_rows: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    empty_fit = np.zeros(len(fit_rows), dtype=bool)
    alpha, _, fit_score = _fit_group_alphas(
        radial[fit_rows], empty_fit, target[fit_rows], importance[fit_rows]
    )
    validation_prediction = _blend_phase(radial[validation_rows], alpha)
    validation_score = _phase_score(
        validation_prediction,
        target[validation_rows],
        importance[validation_rows],
    )
    control = {
        "name": "no_gate",
        "column": -1,
        "op": "none",
        "threshold": 0.0,
        "alpha_false": alpha,
        "alpha_true": alpha,
        "fit_score": fit_score,
        "inner_validation_score": validation_score,
    }
    trials = [control, *trials]
    if validation_score >= float(selected["inner_validation_score"]):
        return control, trials
    return selected, trials


def _with_no_gate_fallback_nmse(
    selected: dict[str, Any],
    trials: list[dict[str, Any]],
    radial: np.ndarray,
    offset: np.ndarray,
    cross: np.ndarray,
    fit_rows: np.ndarray,
    validation_rows: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    empty_fit = np.zeros(len(fit_rows), dtype=bool)
    alpha, _, fit_q90, fit_mean = _fit_group_alphas_nmse(
        radial[fit_rows],
        empty_fit,
        offset[fit_rows],
        cross[fit_rows],
    )
    validation_prediction = _blend_phase(radial[validation_rows], alpha)
    validation_nmse = _phase_nmse(
        validation_prediction, offset[validation_rows], cross[validation_rows]
    )
    control = {
        "name": "no_gate",
        "column": -1,
        "op": "none",
        "threshold": 0.0,
        "alpha_false": alpha,
        "alpha_true": alpha,
        "fit_position_nmse_q90": fit_q90,
        "fit_position_nmse_mean": fit_mean,
        "inner_validation_position_nmse_q90": float(
            np.quantile(validation_nmse, 0.9)
        ),
        "inner_validation_position_nmse_mean": float(np.mean(validation_nmse)),
    }
    trials = [control, *trials]
    selected_pair = (
        float(selected["inner_validation_position_nmse_q90"]),
        float(selected["inner_validation_position_nmse_mean"]),
    )
    control_pair = (
        float(control["inner_validation_position_nmse_q90"]),
        float(control["inner_validation_position_nmse_mean"]),
    )
    if control_pair <= selected_pair:
        return control, trials
    return selected, trials


def _refit_rule_alphas(
    rule: dict[str, Any],
    values: np.ndarray,
    radial: np.ndarray,
    target: np.ndarray,
    importance: np.ndarray,
    rows: np.ndarray,
) -> dict[str, Any]:
    group = _rule_group(values, rule)
    alpha_false, alpha_true, score = _fit_group_alphas(
        radial[rows], group[rows], target[rows], importance[rows]
    )
    return {
        **rule,
        "alpha_false": alpha_false,
        "alpha_true": alpha_true,
        "full_training_score": score,
        "full_training_group_fraction": float(np.mean(group[rows])),
    }


def _refit_rule_alphas_nmse(
    rule: dict[str, Any],
    values: np.ndarray,
    radial: np.ndarray,
    offset: np.ndarray,
    cross: np.ndarray,
    rows: np.ndarray,
) -> dict[str, Any]:
    group = _rule_group(values, rule)
    alpha_false, alpha_true, q90, mean = _fit_group_alphas_nmse(
        radial[rows], group[rows], offset[rows], cross[rows]
    )
    return {
        **rule,
        "alpha_false": alpha_false,
        "alpha_true": alpha_true,
        "full_training_position_nmse_q90": q90,
        "full_training_position_nmse_mean": mean,
        "full_training_group_fraction": float(np.mean(group[rows])),
    }


def fit_pointcloud_phase_gate(
    work_dir: Path,
    *,
    seed: int,
    permutation_seed: int,
    inner_validation_fraction: float,
    k_max: float,
    k_step: float,
) -> dict[str, Any]:
    import torch

    work_dir = work_dir.resolve()
    outputs = [GATE_CALIBRATION_FILENAME, GATE_MODEL_FILENAME]
    existing = [name for name in outputs if (work_dir / name).exists()]
    if existing:
        raise FileExistsError(f"point-cloud gate artifacts already exist: {existing}")
    manifest, split, positions, targets, true_log_rms, _ = _training_arrays(work_dir)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    phase_data = np.load(work_dir / PHASE_TARGET_FILENAME, allow_pickle=False)
    if not np.array_equal(train_indices, phase_data["train_indices"]):
        raise RuntimeError("v8 phase targets do not match the current training split")
    train_phase = np.asarray(phase_data["train_phase"], dtype=np.complex64)
    train_importance = np.asarray(phase_data["train_importance"], dtype=np.float64)
    valid_rows = np.flatnonzero(np.asarray(phase_data["train_valid"], dtype=bool))
    if len(valid_rows) < 20:
        raise RuntimeError("too few valid phase targets for gate calibration")
    geometry = np.load(work_dir / POINTCLOUD_FEATURE_FILENAME, allow_pickle=False)
    pointcloud_all = np.asarray(geometry["features"], dtype=np.float32)
    if pointcloud_all.shape != (len(positions), len(FEATURE_NAMES)):
        raise RuntimeError("point-cloud feature shape does not match cached positions")
    if not np.isfinite(pointcloud_all).all():
        raise ValueError("point-cloud geometry contains NaN or Inf")
    pointcloud_train = pointcloud_all[train_indices]
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_log_rms = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )
    train_nmse_offset, train_nmse_cross = _phase_nmse_components(
        targets,
        base_targets,
        true_log_rms,
        base_log_rms,
        train_indices,
    )

    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    train_anchor, _ = nearest_training_neighbours(
        positions, train_indices, train_indices, 1, exclude_same_index=True
    )
    basic_train, train_range_delta = _basic_geometry(
        positions, train_indices, train_anchor[:, 0], bs_position
    )
    rng = np.random.default_rng(seed)
    order = rng.permutation(valid_rows)
    inner_validation_size = max(1, int(round(len(valid_rows) * inner_validation_fraction)))
    inner_validation_rows = np.sort(order[:inner_validation_size])
    inner_fit_rows = np.sort(order[inner_validation_size:])
    if not len(inner_fit_rows):
        raise RuntimeError("inner fit split is empty")

    inner_k, inner_bias, inner_fit_resultant = _fit_radial_phase(
        train_range_delta[inner_fit_rows],
        train_phase[inner_fit_rows],
        train_importance[inner_fit_rows],
        k_max=k_max,
        k_step=k_step,
    )
    inner_radial = _predict_radial(train_range_delta, inner_k, inner_bias)
    point_rules, basic_rules = _candidate_rules(
        pointcloud_train, basic_train, inner_fit_rows
    )
    selected_point, point_trials = _select_rule_nmse(
        point_rules,
        pointcloud_train,
        inner_radial,
        train_nmse_offset,
        train_nmse_cross,
        inner_fit_rows,
        inner_validation_rows,
    )
    selected_point, point_trials = _with_no_gate_fallback_nmse(
        selected_point,
        point_trials,
        inner_radial,
        train_nmse_offset,
        train_nmse_cross,
        inner_fit_rows,
        inner_validation_rows,
    )
    selected_basic, basic_trials = _select_rule_nmse(
        basic_rules,
        basic_train,
        inner_radial,
        train_nmse_offset,
        train_nmse_cross,
        inner_fit_rows,
        inner_validation_rows,
    )
    selected_basic, basic_trials = _with_no_gate_fallback_nmse(
        selected_basic,
        basic_trials,
        inner_radial,
        train_nmse_offset,
        train_nmse_cross,
        inner_fit_rows,
        inner_validation_rows,
    )

    checkpoint = torch.load(
        work_dir / PHASE_CHECKPOINT_FILENAME,
        map_location="cpu",
        weights_only=False,
    )
    bias_value = np.asarray(checkpoint["radial_bias"], dtype=np.float32)
    full_bias = complex(float(bias_value[0]), float(bias_value[1]))
    full_radial = _predict_radial(
        train_range_delta, float(checkpoint["radial_k"]), full_bias
    )
    final_point = _refit_rule_alphas_nmse(
        selected_point,
        pointcloud_train,
        full_radial,
        train_nmse_offset,
        train_nmse_cross,
        valid_rows,
    )
    final_basic = _refit_rule_alphas_nmse(
        selected_basic,
        basic_train,
        full_radial,
        train_nmse_offset,
        train_nmse_cross,
        valid_rows,
    )

    true_train_group = _rule_group(pointcloud_train, final_point)
    shuffled_train_group = true_train_group.copy()
    shuffled_train_group[valid_rows] = shuffled_train_group[
        np.random.default_rng(permutation_seed).permutation(valid_rows)
    ]
    (
        shuffled_alpha_false,
        shuffled_alpha_true,
        shuffled_q90,
        shuffled_mean,
    ) = _fit_group_alphas_nmse(
        full_radial[valid_rows],
        shuffled_train_group[valid_rows],
        train_nmse_offset[valid_rows],
        train_nmse_cross[valid_rows],
    )
    val_point_group = _rule_group(pointcloud_all[val_indices], final_point)
    val_permutation = np.random.default_rng(permutation_seed + 1).permutation(
        len(val_indices)
    )
    shuffled_val_group = val_point_group[val_permutation]
    np.savez(
        work_dir / GATE_MODEL_FILENAME,
        validation_indices=val_indices,
        validation_shuffled_group=shuffled_val_group,
        seed=np.asarray(seed),
        permutation_seed=np.asarray(permutation_seed),
    )
    result = {
        "completed_at": utc_now(),
        "fit_scope": "all thresholds, rules, and strengths selected from training positions only",
        "outer_validation_target_usage": "none during fit or selection",
        "train_samples": int(len(train_indices)),
        "valid_train_phase_samples": int(len(valid_rows)),
        "inner_fit_samples": int(len(inner_fit_rows)),
        "inner_validation_samples": int(len(inner_validation_rows)),
        "inner_radial": {
            "k": inner_k,
            "bias": [inner_bias.real, inner_bias.imag],
            "fit_resultant": inner_fit_resultant,
        },
        "pointcloud_gate": {
            "selected_inner": selected_point,
            "final": final_point,
            "trials": point_trials,
        },
        "basic_distance_gate": {
            "selected_inner": selected_basic,
            "final": final_basic,
            "trials": basic_trials,
        },
        "shuffled_control": {
            "permutation_seed": permutation_seed,
            "alpha_false": shuffled_alpha_false,
            "alpha_true": shuffled_alpha_true,
            "full_training_position_nmse_q90": shuffled_q90,
            "full_training_position_nmse_mean": shuffled_mean,
            "validation_group_permutation_seed": permutation_seed + 1,
        },
        "v8_radial": {
            "k": float(checkpoint["radial_k"]),
            "bias": [full_bias.real, full_bias.imag],
            "alpha": float(checkpoint["radial_alpha"]),
        },
        "feature_names": FEATURE_NAMES,
        "evidence_level": "exploratory_post_hoc_single_outer_split",
    }
    save_json(work_dir / GATE_CALIBRATION_FILENAME, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def evaluate_pointcloud_phase_gate(
    work_dir: Path,
    *,
    batch_size: int,
    limit: int,
) -> dict[str, dict[str, Any]]:
    work_dir = work_dir.resolve()
    manifest, split, positions, targets, _, delay_indices = _training_arrays(work_dir)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    full_val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    val_indices = full_val_indices[:limit] if limit > 0 else full_val_indices
    calibration = json.loads(
        (work_dir / GATE_CALIBRATION_FILENAME).read_text(encoding="utf-8")
    )
    gate_model = np.load(work_dir / GATE_MODEL_FILENAME, allow_pickle=False)
    if not np.array_equal(full_val_indices, gate_model["validation_indices"]):
        raise RuntimeError("gate checkpoint does not match current validation split")
    pointcloud_all = np.load(
        work_dir / POINTCLOUD_FEATURE_FILENAME, allow_pickle=False
    )["features"]
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    val_anchor, _ = nearest_training_neighbours(
        positions, val_indices, train_indices, 1, exclude_same_index=False
    )
    basic_val, val_range_delta = _basic_geometry(
        positions, val_indices, val_anchor[:, 0], bs_position
    )
    radial_config = calibration["v8_radial"]
    radial_bias = complex(*radial_config["bias"])
    raw_radial = _predict_radial(
        val_range_delta, float(radial_config["k"]), radial_bias
    )
    point_rule = calibration["pointcloud_gate"]["final"]
    basic_rule = calibration["basic_distance_gate"]["final"]
    point_group = _rule_group(np.asarray(pointcloud_all[val_indices]), point_rule)
    basic_group = _rule_group(basic_val, basic_rule)
    shuffled_group = np.asarray(
        gate_model["validation_shuffled_group"][: len(val_indices)], dtype=bool
    )
    shuffled_config = calibration["shuffled_control"]
    phase_predictions = {
        "v2-reference": np.ones(len(val_indices), dtype=np.complex64),
        "radial-physics": _blend_phase(raw_radial, float(radial_config["alpha"])),
        "basic-distance-gate": _apply_group_gate(
            raw_radial,
            basic_group,
            float(basic_rule["alpha_false"]),
            float(basic_rule["alpha_true"]),
        ),
        "pointcloud-gate": _apply_group_gate(
            raw_radial,
            point_group,
            float(point_rule["alpha_false"]),
            float(point_rule["alpha_true"]),
        ),
        "pointcloud-gate-shuffled": _apply_group_gate(
            raw_radial,
            shuffled_group,
            float(shuffled_config["alpha_false"]),
            float(shuffled_config["alpha_true"]),
        ),
    }
    expected_outputs = [
        work_dir / f"metrics_pointcloud-phase-gate-v9-{name}.json"
        for name in phase_predictions
    ]
    existing = [str(path) for path in expected_outputs if path.exists()]
    if existing:
        raise FileExistsError(f"point-cloud gate metric artifacts already exist: {existing}")

    phase_data = np.load(work_dir / PHASE_TARGET_FILENAME, allow_pickle=False)
    validation_phase = np.asarray(phase_data["validation_phase"][: len(val_indices)])
    validation_importance = np.asarray(
        phase_data["validation_importance"][: len(val_indices)]
    )
    validation_valid = np.asarray(
        phase_data["validation_valid"][: len(val_indices)], dtype=bool
    )
    if not np.array_equal(
        val_indices, np.asarray(phase_data["validation_indices"][: len(val_indices)])
    ):
        raise RuntimeError("v8 phase diagnostics do not match validation split")
    metric_sets = {name: StreamingCompetitionMetrics() for name in phase_predictions}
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
        for name, phase in phase_predictions.items():
            corrected = prediction * phase[start:stop, None, None, None]
            for offset in range(len(query)):
                metric_sets[name].update(true[offset], corrected[offset])
        print(
            f"evaluate point-cloud phase gate {stop}/{len(val_indices)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    results: dict[str, dict[str, Any]] = {}
    for name, metrics in metric_sets.items():
        phase = phase_predictions[name]
        valid = validation_valid
        result = metrics.compute()
        result.update(
            {
                "method": f"pointcloud-phase-gate-v9-{name}",
                "completed_at": utc_now(),
                "validation_indices_count": int(len(val_indices)),
                "candidate_scope": "training split only",
                "outer_validation_target_usage": "evaluation only; never used for fitting or selection",
                "validation_phase_circular_cosine": float(
                    np.mean(np.real(np.conj(phase[valid]) * validation_phase[valid]))
                ),
                "validation_phase_importance_weighted_circular_cosine": _phase_score(
                    phase[valid],
                    validation_phase[valid],
                    validation_importance[valid],
                ),
                "pointcloud_gate_rule": point_rule["name"],
                "basic_gate_rule": basic_rule["name"],
                "evidence_level": "exploratory_post_hoc_single_outer_split",
                "elapsed_seconds": time.time() - started,
            }
        )
        save_json(work_dir / f"metrics_{result['method']}.json", result)
        results[name] = result
    print(
        json.dumps({"calibration": calibration, "metrics": results}, ensure_ascii=False, indent=2)
    )
    return results
