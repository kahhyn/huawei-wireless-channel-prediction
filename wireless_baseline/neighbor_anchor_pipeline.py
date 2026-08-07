from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .bounded_pas_predictor_pipeline import _v10_phase_scale
from .confidence_scale_pipeline import (
    POINTCLOUD_COLUMNS,
    _predict_weighted_ridge,
    _unpack_model,
)
from .global_phase_pipeline import _predict_radial
from .headroom_attribution_pipeline import _true_channels
from .local_neural import (
    local_pair_features,
    nearest_external_neighbours,
    nearest_training_neighbours,
    normalize_pair_features,
)
from .local_pipeline import _training_arrays
from .metrics import StreamingCompetitionMetrics
from .pipeline import _required_source_paths, resolve_device, save_json, utc_now
from .pointcloud_gate_pipeline import POINTCLOUD_FEATURE_FILENAME
from .residual_pipeline import _load_residual_model
from .robust_map_pipeline import BASE_POWER_FILENAME, BASE_TARGET_FILENAME
from .transforms import normalized_target_to_channel_np


CHECKPOINT_FILENAME = "neighbor_anchor_selector_v19.joblib"
FIT_FILENAME = "neighbor_anchor_selector_v19_fit.json"
EVALUATION_FILENAME = "neighbor_anchor_selector_v19_evaluation.json"
REPORT_FILENAME = "neighbor_anchor_selector_v19_report.json"
METHODS = (
    "v10-reference",
    "position-selector",
    "pointcloud-selector",
    "pointcloud-selector-shuffled",
    "oracle-best-anchor",
)
POSITION_FEATURE_NAMES = (
    "candidate_rank_fraction",
    "xy_distance",
    "log1p_xy_distance",
    "delta_x",
    "delta_y",
    "delta_z",
    "xyz_distance",
    "query_bs_range",
    "anchor_bs_range",
    "range_delta",
    "radial_phase_real",
    "radial_phase_imag",
    "query_x",
    "query_y",
    "query_z",
    "anchor_x",
    "anchor_y",
    "anchor_z",
)
POINT_FEATURE_NAMES = tuple(
    f"{kind}_{column}"
    for kind in ("query", "anchor", "difference", "absolute_difference")
    for column in (
        "los_min_clearance",
        "los_fraction_lt_0p3",
        "los_fraction_lt_0p5",
        "los_obstructed_0p5",
        "los_first_obstruction_fraction",
        "nearest_wall_distance",
        "wall_points_within_5m",
        "wall_points_within_10m",
    )
)


def _unit_phase(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.complex128)
    magnitude = np.abs(value)
    return np.divide(
        value,
        magnitude,
        out=np.ones_like(value),
        where=magnitude > 1e-30,
    ).astype(np.complex64)


def _phase_targets_by_position(
    phase_path: Path, position_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phase_data = np.load(phase_path, allow_pickle=False)
    phase = np.ones(position_count, dtype=np.complex64)
    importance = np.zeros(position_count, dtype=np.float64)
    valid = np.zeros(position_count, dtype=bool)
    for prefix in ("train", "validation"):
        indices = np.asarray(phase_data[f"{prefix}_indices"], dtype=np.int64)
        phase[indices] = np.asarray(phase_data[f"{prefix}_phase"], dtype=np.complex64)
        importance[indices] = np.asarray(
            phase_data[f"{prefix}_importance"], dtype=np.float64
        )
        valid[indices] = np.asarray(phase_data[f"{prefix}_valid"], dtype=bool)
    return phase, importance, valid


def build_anchor_pair_features(
    query_positions: np.ndarray,
    anchor_positions: np.ndarray,
    query_point_features: np.ndarray,
    anchor_point_features: np.ndarray,
    bs_position: np.ndarray,
    radial_k: float,
    radial_bias: complex,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return deployment-available pair features and radial phase candidates."""
    # The fitted v10 radial law was calibrated with float32 position geometry.
    # Keep that arithmetic here so candidate rank zero exactly reproduces the
    # frozen validation baseline instead of introducing a tiny phase-only
    # difference from float64 range calculations.
    query = np.asarray(query_positions, dtype=np.float32)
    anchor = np.asarray(anchor_positions, dtype=np.float32)
    if query.ndim != 2 or query.shape[1] != 3:
        raise ValueError(f"unexpected query-position shape {query.shape}")
    if anchor.ndim != 3 or anchor.shape[0] != len(query) or anchor.shape[2] != 3:
        raise ValueError(f"unexpected anchor-position shape {anchor.shape}")
    query_point = np.asarray(query_point_features, dtype=np.float64)
    anchor_point = np.asarray(anchor_point_features, dtype=np.float64)
    if query_point.ndim != 2 or query_point.shape[0] != len(query):
        raise ValueError(f"unexpected query point-feature shape {query_point.shape}")
    if (
        anchor_point.ndim != 3
        or anchor_point.shape[:2] != anchor.shape[:2]
        or anchor_point.shape[2] != query_point.shape[1]
    ):
        raise ValueError(f"unexpected anchor point-feature shape {anchor_point.shape}")

    k = anchor.shape[1]
    delta = query[:, None, :] - anchor
    xy_distance = np.linalg.norm(delta[..., :2], axis=2)
    xyz_distance = np.linalg.norm(delta, axis=2)
    bs = np.asarray(bs_position, dtype=np.float32).reshape(1, 3)
    query_range = np.linalg.norm(query - bs, axis=1)
    anchor_range = np.linalg.norm(anchor - bs[:, None, :], axis=2)
    range_delta = query_range[:, None] - anchor_range
    phase = _predict_radial(range_delta, radial_k, radial_bias)
    rank = np.broadcast_to(
        np.arange(k, dtype=np.float64)[None, :] / max(k - 1, 1),
        (len(query), k),
    )
    query_expanded = np.broadcast_to(query[:, None, :], anchor.shape)
    position = np.concatenate(
        [
            rank[..., None],
            xy_distance[..., None],
            np.log1p(xy_distance)[..., None],
            delta,
            xyz_distance[..., None],
            np.broadcast_to(query_range[:, None, None], (len(query), k, 1)),
            anchor_range[..., None],
            range_delta[..., None],
            phase.real[..., None],
            phase.imag[..., None],
            query_expanded,
            anchor,
        ],
        axis=2,
    )
    query_point_expanded = np.broadcast_to(
        query_point[:, None, :], anchor_point.shape
    )
    difference = query_point_expanded - anchor_point
    full = np.concatenate(
        [
            position,
            query_point_expanded,
            anchor_point,
            difference,
            np.abs(difference),
        ],
        axis=2,
    ).astype(np.float32)
    if not np.isfinite(full).all() or not np.isfinite(phase).all():
        raise ValueError("anchor pair features contain NaN or Inf")
    return full, phase.astype(np.complex64), position.shape[2]


def _training_candidate_pairs(
    positions: np.ndarray,
    query_indices: np.ndarray,
    candidate_indices: np.ndarray,
    point_features: np.ndarray,
    bs_position: np.ndarray,
    *,
    candidate_k: int,
    radial_k: float,
    radial_bias: complex,
    exclude_same_index: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    neighbours, _ = nearest_training_neighbours(
        positions,
        query_indices,
        candidate_indices,
        candidate_k,
        exclude_same_index=exclude_same_index,
    )
    features, phase, position_dim = build_anchor_pair_features(
        positions[query_indices],
        positions[neighbours],
        point_features[query_indices],
        point_features[neighbours],
        bs_position,
        radial_k,
        radial_bias,
    )
    return neighbours, features, phase, position_dim


def _fit_histogram_regressor(
    features: np.ndarray,
    target: np.ndarray,
    sample_weight: np.ndarray,
    *,
    seed: int,
    max_iter: int,
) -> Any:
    from sklearn.ensemble import HistGradientBoostingRegressor

    min_leaf = max(5, min(40, len(target) // 200))
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=max_iter,
        max_leaf_nodes=31,
        min_samples_leaf=min_leaf,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )
    model.fit(
        np.asarray(features, dtype=np.float32),
        np.asarray(target, dtype=np.float64),
        sample_weight=np.asarray(sample_weight, dtype=np.float64),
    )
    return model


def _weighted_agreement(
    predicted_phase: np.ndarray,
    target_phase: np.ndarray,
    importance: np.ndarray,
) -> float:
    agreement = np.real(
        np.conj(np.asarray(predicted_phase)) * np.asarray(target_phase)
    )
    weight = np.asarray(importance, dtype=np.float64)
    return float(np.sum(weight * agreement) / max(float(np.sum(weight)), 1e-30))


def _rank_summary(ranks: np.ndarray) -> dict[str, float | int]:
    value = np.asarray(ranks, dtype=np.int64)
    return {
        "mean": float(np.mean(value)),
        "median": float(np.median(value)),
        "q90": float(np.quantile(value, 0.9)),
        "max": int(np.max(value)),
        "rank0_fraction": float(np.mean(value == 0)),
    }


def fit_neighbor_anchor_selector(
    work_dir: Path,
    output_dir: Path,
    *,
    candidate_k: int,
    seed: int,
    permutation_seed: int,
    max_iter: int,
    max_train_queries: int = 0,
) -> dict[str, Any]:
    import joblib

    work_dir = work_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / CHECKPOINT_FILENAME
    fit_path = output_dir / FIT_FILENAME
    if checkpoint_path.exists() or fit_path.exists():
        raise FileExistsError("v19 fit artifacts already exist")

    manifest, split, positions, _, _, _ = _training_arrays(work_dir)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    confidence = np.load(
        work_dir / "confidence_scale_v10.npz", allow_pickle=False
    )
    radial_k = float(confidence["radial_k"])
    bias_value = np.asarray(confidence["radial_bias"], dtype=np.float64)
    radial_bias = complex(float(bias_value[0]), float(bias_value[1]))
    phase_target, importance, valid = _phase_targets_by_position(
        work_dir / "global_phase_targets_v8.npz", len(positions)
    )
    query_indices = train_indices[valid[train_indices]]
    if max_train_queries > 0 and len(query_indices) > max_train_queries:
        query_indices = np.sort(
            np.random.default_rng(seed).choice(
                query_indices, size=max_train_queries, replace=False
            )
        )
    if candidate_k > len(train_indices) - 1:
        raise ValueError("candidate_k exceeds leave-one-out training candidates")
    pointcloud = np.asarray(
        np.load(
            work_dir / POINTCLOUD_FEATURE_FILENAME, allow_pickle=False
        )["features"][:, POINTCLOUD_COLUMNS],
        dtype=np.float32,
    )
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    neighbours, features, candidate_phase, position_dim = (
        _training_candidate_pairs(
            positions,
            query_indices,
            train_indices,
            pointcloud,
            bs_position,
            candidate_k=candidate_k,
            radial_k=radial_k,
            radial_bias=radial_bias,
            exclude_same_index=True,
        )
    )
    del neighbours
    agreement = np.real(
        np.conj(candidate_phase)
        * phase_target[query_indices, None]
    ).astype(np.float32)
    query_weight = importance[query_indices]
    query_weight /= max(float(np.mean(query_weight)), 1e-30)
    sample_weight = np.repeat(
        query_weight[:, None] / candidate_k, candidate_k, axis=1
    ).reshape(-1)
    flat_features = features.reshape(-1, features.shape[-1])
    flat_target = agreement.reshape(-1)

    permutation = np.random.default_rng(permutation_seed).permutation(
        len(positions)
    )
    _, shuffled_features, _, shuffled_position_dim = _training_candidate_pairs(
        positions,
        query_indices,
        train_indices,
        pointcloud[permutation],
        bs_position,
        candidate_k=candidate_k,
        radial_k=radial_k,
        radial_bias=radial_bias,
        exclude_same_index=True,
    )
    if shuffled_position_dim != position_dim:
        raise RuntimeError("position feature dimensions differ")

    started = time.time()
    position_model = _fit_histogram_regressor(
        flat_features[:, :position_dim],
        flat_target,
        sample_weight,
        seed=seed,
        max_iter=max_iter,
    )
    point_model = _fit_histogram_regressor(
        flat_features,
        flat_target,
        sample_weight,
        seed=seed,
        max_iter=max_iter,
    )
    shuffled_model = _fit_histogram_regressor(
        shuffled_features.reshape(-1, shuffled_features.shape[-1]),
        flat_target,
        sample_weight,
        seed=seed,
        max_iter=max_iter,
    )
    checkpoint = {
        "schema_version": 1,
        "candidate_k": candidate_k,
        "seed": seed,
        "permutation_seed": permutation_seed,
        "permutation": permutation,
        "position_dim": position_dim,
        "feature_dim": features.shape[-1],
        "position_feature_names": POSITION_FEATURE_NAMES,
        "point_feature_names": POINT_FEATURE_NAMES,
        "radial_k": radial_k,
        "radial_bias": radial_bias,
        "train_indices": train_indices,
        "position_model": position_model,
        "point_model": point_model,
        "shuffled_model": shuffled_model,
    }
    joblib.dump(checkpoint, checkpoint_path)

    fit_prediction = {
        "position": position_model.predict(flat_features[:, :position_dim]),
        "pointcloud": point_model.predict(flat_features),
        "shuffled": shuffled_model.predict(
            shuffled_features.reshape(-1, shuffled_features.shape[-1])
        ),
    }
    fit_result = {
        "completed_at": utc_now(),
        "work_dir": str(work_dir),
        "output_dir": str(output_dir),
        "fit_scope": "outer-training receiver positions only",
        "test_label_usage": "none",
        "candidate_k": candidate_k,
        "training_queries": int(len(query_indices)),
        "training_pairs": int(len(flat_target)),
        "position_feature_dim": int(position_dim),
        "pointcloud_feature_dim": int(features.shape[-1]),
        "max_iter": max_iter,
        "weighted_training_mse": {
            name: float(
                np.average(
                    (np.asarray(value) - flat_target) ** 2,
                    weights=sample_weight,
                )
            )
            for name, value in fit_prediction.items()
        },
        "checkpoint": str(checkpoint_path),
        "elapsed_seconds": time.time() - started,
        "evidence_level": (
            "smoke_only" if max_train_queries > 0 else "exploratory_single_outer_split"
        ),
    }
    save_json(fit_path, fit_result)
    print(json.dumps(fit_result, ensure_ascii=False, indent=2))
    return fit_result


def evaluate_neighbor_anchor_selector(
    work_dir: Path,
    output_dir: Path,
    *,
    batch_size: int,
    limit: int = 0,
) -> dict[str, Any]:
    import joblib

    work_dir = work_dir.resolve()
    output_dir = output_dir.resolve()
    evaluation_path = output_dir / EVALUATION_FILENAME
    if evaluation_path.exists():
        raise FileExistsError(evaluation_path)
    checkpoint = joblib.load(output_dir / CHECKPOINT_FILENAME)
    manifest, split, positions, _, _, delay_indices = _training_arrays(work_dir)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    full_validation = np.asarray(split["val_indices"], dtype=np.int64)
    validation_indices = full_validation[:limit] if limit > 0 else full_validation
    pointcloud = np.asarray(
        np.load(
            work_dir / POINTCLOUD_FEATURE_FILENAME, allow_pickle=False
        )["features"][:, POINTCLOUD_COLUMNS],
        dtype=np.float32,
    )
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    neighbours, features, candidate_phase, position_dim = (
        _training_candidate_pairs(
            positions,
            validation_indices,
            train_indices,
            pointcloud,
            bs_position,
            candidate_k=int(checkpoint["candidate_k"]),
            radial_k=float(checkpoint["radial_k"]),
            radial_bias=complex(checkpoint["radial_bias"]),
            exclude_same_index=False,
        )
    )
    del neighbours
    if position_dim != int(checkpoint["position_dim"]):
        raise RuntimeError("v19 checkpoint position feature dimension mismatch")
    rows = np.arange(len(validation_indices))
    scores = {
        "position-selector": checkpoint["position_model"]
        .predict(features.reshape(-1, features.shape[-1])[:, :position_dim])
        .reshape(len(validation_indices), -1),
        "pointcloud-selector": checkpoint["point_model"]
        .predict(features.reshape(-1, features.shape[-1]))
        .reshape(len(validation_indices), -1),
    }
    permutation = np.asarray(checkpoint["permutation"], dtype=np.int64)
    _, shuffled_features, _, _ = _training_candidate_pairs(
        positions,
        validation_indices,
        train_indices,
        pointcloud[permutation],
        bs_position,
        candidate_k=int(checkpoint["candidate_k"]),
        radial_k=float(checkpoint["radial_k"]),
        radial_bias=complex(checkpoint["radial_bias"]),
        exclude_same_index=False,
    )
    scores["pointcloud-selector-shuffled"] = (
        checkpoint["shuffled_model"]
        .predict(shuffled_features.reshape(-1, shuffled_features.shape[-1]))
        .reshape(len(validation_indices), -1)
    )
    selected_rank = {
        name: np.argmax(value, axis=1).astype(np.int64)
        for name, value in scores.items()
    }

    phase_target, importance, valid = _phase_targets_by_position(
        work_dir / "global_phase_targets_v8.npz", len(positions)
    )
    target = phase_target[validation_indices]
    agreement = np.real(np.conj(candidate_phase) * target[:, None])
    oracle_rank = np.argmax(agreement, axis=1).astype(np.int64)
    selected_rank["oracle-best-anchor"] = oracle_rank

    reference_phase, scale, reference_anchor = _v10_phase_scale(
        work_dir,
        positions,
        train_indices,
        validation_indices,
        bs_position,
        exclude_same_index=False,
    )
    if np.max(np.abs(reference_phase - candidate_phase[:, 0])) > 2e-5:
        raise RuntimeError("candidate rank zero does not reproduce v10 phase anchor")
    phases = {"v10-reference": reference_phase}
    for name, rank in selected_rank.items():
        phases[name] = candidate_phase[rows, rank]

    source = _required_source_paths(Path(manifest["project_root"]))
    channels = np.load(
        source["train_channel"], mmap_mode="r", allow_pickle=False
    )
    original_indices = np.asarray(split["original_indices"], dtype=np.int64)
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_power = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )
    accumulators = {name: StreamingCompetitionMetrics() for name in METHODS}
    started = time.time()
    for start in range(0, len(validation_indices), batch_size):
        stop = min(len(validation_indices), start + batch_size)
        query = validation_indices[start:stop]
        base = normalized_target_to_channel_np(
            np.asarray(base_targets[query], dtype=np.float32),
            np.asarray(base_power[query], dtype=np.float32),
            delay_indices,
        )
        base = base * scale[start:stop, None, None, None]
        true = _true_channels(channels, original_indices, query)
        for name in METHODS:
            prediction = (
                base * phases[name][start:stop, None, None, None]
            ).astype(np.complex64)
            accumulators[name].update(true, prediction)
        print(
            f"evaluate v19 anchors {stop}/{len(validation_indices)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    metrics: dict[str, dict[str, Any]] = {}
    valid_weight = importance[validation_indices].copy()
    valid_weight[~valid[validation_indices]] = 0.0
    rank_summaries = {
        "v10-reference": _rank_summary(np.zeros(len(validation_indices), dtype=int))
    }
    for name, rank in selected_rank.items():
        rank_summaries[name] = _rank_summary(rank)
    for name in METHODS:
        result = accumulators[name].compute()
        result.update(
            {
                "method": f"neighbor-anchor-v19-{name}",
                "completed_at": utc_now(),
                "validation_samples": int(len(validation_indices)),
                "candidate_k": int(checkpoint["candidate_k"]),
                "selected_rank": rank_summaries[name],
                "weighted_circular_agreement": _weighted_agreement(
                    phases[name], target, valid_weight
                ),
                "outer_validation_target_usage": (
                    "oracle selection and final evaluation only"
                    if name == "oracle-best-anchor"
                    else "final evaluation only"
                ),
                "test_label_usage": "none",
                "evidence_level": (
                    "diagnostic_oracle"
                    if name == "oracle-best-anchor"
                    else (
                        "smoke_only"
                        if limit > 0
                        else "exploratory_single_outer_split"
                    )
                ),
            }
        )
        save_json(output_dir / f"metrics_{result['method']}.json", result)
        metrics[name] = result
    evaluation = {
        "completed_at": utc_now(),
        "research_question": (
            "Can a deployment-available selector choose a better phase anchor "
            "from the nearest candidate pool while frozen v10 shape and scale remain fixed?"
        ),
        "metrics": metrics,
        "fixed_components": [
            "v2 angle-delay shape",
            "v10 positive confidence scale",
            "v10 radial phase law",
        ],
        "treatment": "phase reference anchor only",
        "oracle_target_usage": "outer validation only; oracle cannot be submitted",
        "elapsed_seconds": time.time() - started,
    }
    save_json(evaluation_path, evaluation)
    print(json.dumps(evaluation, ensure_ascii=False, indent=2))
    return evaluation


def _method_checks(
    baseline: dict[str, Any],
    treatment: dict[str, Any],
) -> dict[str, bool]:
    return {
        "composite_gain_at_least_0p0005": (
            float(treatment["composite_score"])
            >= float(baseline["composite_score"]) + 0.0005
        ),
        "global_nmse_drop_at_least_0p005": (
            float(treatment["C3_global_NMSE"])
            <= float(baseline["C3_global_NMSE"]) - 0.005
        ),
        "pas_invariant": abs(
            float(treatment["C1_PAS_cosine"])
            - float(baseline["C1_PAS_cosine"])
        )
        <= 1e-6,
        "pdp_invariant": abs(
            float(treatment["C2_PDP_cosine"])
            - float(baseline["C2_PDP_cosine"])
        )
        <= 1e-6,
        "q90_guard": float(treatment["position_NMSE_q90"])
        <= 1.02 * float(baseline["position_NMSE_q90"]),
        "circular_agreement_improves": float(
            treatment["weighted_circular_agreement"]
        )
        > float(baseline["weighted_circular_agreement"]),
    }


def report_neighbor_anchor_selector(
    output_dir: Path,
) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    output_path = output_dir / REPORT_FILENAME
    if output_path.exists():
        raise FileExistsError(output_path)
    evaluation = json.loads(
        (output_dir / EVALUATION_FILENAME).read_text(encoding="utf-8")
    )
    metrics = evaluation["metrics"]
    baseline = metrics["v10-reference"]
    oracle = metrics["oracle-best-anchor"]
    formal_evaluation = (
        int(baseline.get("num_positions", 0)) == 400
        and baseline.get("evidence_level") != "smoke_only"
    )
    method_rows = []
    for name in (
        "position-selector",
        "pointcloud-selector",
        "pointcloud-selector-shuffled",
    ):
        treatment = metrics[name]
        checks = _method_checks(baseline, treatment)
        method_rows.append(
            {
                "method": name,
                "composite_gain": float(treatment["composite_score"])
                - float(baseline["composite_score"]),
                "global_nmse_drop": float(baseline["C3_global_NMSE"])
                - float(treatment["C3_global_NMSE"]),
                "checks": checks,
                "eligible": formal_evaluation and all(checks.values()),
            }
        )
    by_name = {row["method"]: row for row in method_rows}
    point_advantage = (
        float(metrics["pointcloud-selector"]["composite_score"])
        - max(
            float(metrics["position-selector"]["composite_score"]),
            float(metrics["pointcloud-selector-shuffled"]["composite_score"]),
        )
    )
    by_name["pointcloud-selector"]["checks"][
        "beats_position_and_shuffled_by_0p0002"
    ] = point_advantage >= 0.0002
    by_name["pointcloud-selector"]["eligible"] = formal_evaluation and all(
        by_name["pointcloud-selector"]["checks"].values()
    )
    eligible = [
        row
        for row in method_rows
        if row["method"] != "pointcloud-selector-shuffled" and row["eligible"]
    ]
    eligible.sort(key=lambda row: row["composite_gain"], reverse=True)
    selected = eligible[0]["method"] if eligible else None
    oracle_gain = float(oracle["composite_score"]) - float(
        baseline["composite_score"]
    )
    oracle_nmse_drop = float(baseline["C3_global_NMSE"]) - float(
        oracle["C3_global_NMSE"]
    )
    report = {
        "completed_at": utc_now(),
        "verdict": "EXPLORATORY_ONLY",
        "decision": (
            f"generate_submission_with_{selected}"
            if selected is not None
            else (
                "smoke_complete_no_submission"
                if not formal_evaluation
                else "stop_neighbor_anchor_submission"
            )
        ),
        "formal_evaluation": formal_evaluation,
        "selected_method": selected,
        "oracle": {
            "composite_gain": oracle_gain,
            "global_nmse_drop": oracle_nmse_drop,
            "headroom_present": oracle_gain >= 0.005
            or oracle_nmse_drop >= 0.05,
            "submission_eligible": False,
            "reason": "uses held-out target phase to choose the anchor",
        },
        "deployable_methods": method_rows,
        "pointcloud_advantage_over_best_control": point_advantage,
        "baseline_metrics": baseline,
        "selected_metrics": metrics[selected] if selected is not None else None,
        "falsifier": (
            "No deployable selector passes the score, NMSE, invariance, q90, "
            "and control-separation gates."
        ),
        "next_decision": (
            "generate one label-free v19 submission"
            if selected is not None
            else (
                "do not submit the oracle; stop discrete phase-anchor selection"
                if (oracle_gain >= 0.005 or oracle_nmse_drop >= 0.05)
                else "stop neighbor-anchor selection because even its oracle lacks headroom"
            )
        ),
    }
    save_json(output_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def predict_test_with_neighbor_anchor(
    work_dir: Path,
    output_dir: Path,
    *,
    data_root: Path,
    backbone_checkpoint: Path,
    pointcloud_path: Path,
    submission_path: Path,
    device_requested: str,
    batch_size: int,
    reference_scope: str = "all",
    limit: int = 0,
) -> dict[str, Any]:
    import joblib
    import torch

    from v10.predict import (
        _basic_features,
        _load_or_prepare_test_geometry,
        validate_submission_array,
    )

    work_dir = work_dir.resolve()
    output_dir = output_dir.resolve()
    data_root = data_root.resolve()
    submission_path = submission_path.resolve()
    if submission_path.exists():
        raise FileExistsError(f"refusing to overwrite {submission_path}")
    partial_path = submission_path.with_name(submission_path.name + ".partial")
    if partial_path.exists():
        raise FileExistsError(partial_path)
    report = json.loads(
        (output_dir / REPORT_FILENAME).read_text(encoding="utf-8")
    )
    selected_method = report.get("selected_method")
    if selected_method not in ("position-selector", "pointcloud-selector"):
        raise RuntimeError(
            "v19 report did not select a deployable method; oracle submission is forbidden"
        )
    checkpoint = joblib.load(output_dir / CHECKPOINT_FILENAME)
    manifest, split, train_positions, targets, log_rms, delay_indices = (
        _training_arrays(work_dir)
    )
    test_positions_all = np.load(
        data_root / "Round1_Test_Pos.npy", allow_pickle=False
    )
    if test_positions_all.shape != (500, 3):
        raise ValueError(f"unexpected test position shape {test_positions_all.shape}")
    test_positions = np.asarray(
        test_positions_all[:limit] if limit > 0 else test_positions_all,
        dtype=np.float64,
    )
    if reference_scope == "all":
        reference_indices = np.arange(len(train_positions), dtype=np.int64)
    elif reference_scope == "train":
        reference_indices = np.asarray(split["train_indices"], dtype=np.int64)
    else:
        raise ValueError("reference_scope must be 'all' or 'train'")

    device = resolve_device(device_requested)
    model, selected_backbone = _load_residual_model(
        backbone_checkpoint.resolve(), device
    )
    backbone_k = int(selected_backbone["k"])
    backbone_neighbours, backbone_distances = nearest_external_neighbours(
        train_positions,
        test_positions,
        reference_indices,
        backbone_k,
    )
    pair_raw = local_pair_features(
        train_positions,
        test_positions,
        backbone_neighbours,
        np.asarray(manifest["bs_position"], dtype=np.float32),
    )
    pair_features = normalize_pair_features(
        pair_raw,
        np.asarray(selected_backbone["feature_mean"], dtype=np.float32),
        np.asarray(selected_backbone["feature_std"], dtype=np.float32),
    )
    nearest_anchor = backbone_neighbours[:, 0]
    basic, _ = _basic_features(
        test_positions,
        train_positions,
        nearest_anchor,
        np.asarray(manifest["bs_position"], dtype=np.float32),
    )
    test_point = _load_or_prepare_test_geometry(
        work_dir,
        test_positions,
        np.asarray(manifest["bs_position"], dtype=np.float32),
        pointcloud_path.resolve(),
    )
    confidence = np.load(
        work_dir / "confidence_scale_v10.npz", allow_pickle=False
    )
    combined = np.concatenate([basic, test_point], axis=1).astype(np.float32)
    scale = np.clip(
        _predict_weighted_ridge(_unpack_model("point", confidence), combined),
        float(confidence["scale_floor"]),
        float(confidence["scale_ceiling"]),
    ).astype(np.float32)

    candidate_indices, _ = nearest_external_neighbours(
        train_positions,
        test_positions,
        reference_indices,
        int(checkpoint["candidate_k"]),
    )
    train_point = np.asarray(
        np.load(
            work_dir / POINTCLOUD_FEATURE_FILENAME, allow_pickle=False
        )["features"][:, POINTCLOUD_COLUMNS],
        dtype=np.float32,
    )
    features, candidate_phase, position_dim = build_anchor_pair_features(
        test_positions,
        train_positions[candidate_indices],
        test_point,
        train_point[candidate_indices],
        np.asarray(manifest["bs_position"], dtype=np.float32),
        float(checkpoint["radial_k"]),
        complex(checkpoint["radial_bias"]),
    )
    flat = features.reshape(-1, features.shape[-1])
    selector = (
        checkpoint["position_model"]
        if selected_method == "position-selector"
        else checkpoint["point_model"]
    )
    model_input = flat[:, :position_dim] if selected_method == "position-selector" else flat
    selector_score = selector.predict(model_input).reshape(len(test_positions), -1)
    selected_rank = np.argmax(selector_score, axis=1)
    phase = candidate_phase[np.arange(len(test_positions)), selected_rank]

    submission_path.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(
        partial_path,
        mode="w+",
        dtype=np.complex64,
        shape=(len(test_positions), 256, 4, 192),
    )
    started = time.time()
    for start in range(0, len(test_positions), batch_size):
        stop = min(len(test_positions), start + batch_size)
        neighbour = backbone_neighbours[start:stop]
        with torch.no_grad():
            target_t, power_t, _ = model(
                torch.from_numpy(np.array(targets[neighbour], copy=True)).to(device),
                torch.from_numpy(
                    np.array(pair_features[start:stop], copy=True)
                ).to(device),
                torch.from_numpy(
                    np.array(backbone_distances[start:stop], copy=True)
                ).to(device),
                torch.from_numpy(
                    np.array(log_rms[neighbour], copy=True)
                ).to(device),
            )
        base = normalized_target_to_channel_np(
            target_t.cpu().numpy().astype(np.float32),
            power_t.cpu().numpy().astype(np.float32),
            delay_indices,
        )
        prediction = (
            base
            * phase[start:stop, None, None, None]
            * scale[start:stop, None, None, None]
        ).astype(np.complex64)
        if not np.isfinite(prediction.real).all() or not np.isfinite(
            prediction.imag
        ).all():
            raise RuntimeError(f"non-finite v19 prediction in {start}:{stop}")
        output[start:stop] = prediction
        print(
            f"predict v19 submission {stop}/{len(test_positions)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    output.flush()
    del output
    saved = np.load(partial_path, mmap_mode="r", allow_pickle=False)
    validate_submission_array(saved, expected_positions=len(test_positions))
    del saved
    partial_path.rename(submission_path)
    result = {
        "completed_at": utc_now(),
        "output": str(submission_path),
        "shape": [len(test_positions), 256, 4, 192],
        "dtype": "complex64",
        "finite": True,
        "method": f"v19-{selected_method}",
        "candidate_k": int(checkpoint["candidate_k"]),
        "selected_rank": _rank_summary(selected_rank),
        "reference_scope": reference_scope,
        "reference_positions": int(len(reference_indices)),
        "test_label_usage": "none",
        "oracle_usage": "none; oracle is diagnostic-only",
        "validation_report": str(output_dir / REPORT_FILENAME),
        "elapsed_seconds": time.time() - started,
    }
    save_json(submission_path.with_suffix(".meta.json"), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
