from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from .local_neural import nearest_training_neighbours
from .local_pipeline import _training_arrays
from .metrics import StreamingCompetitionMetrics
from .pipeline import _required_source_paths, resolve_device, save_json, utc_now
from .robust_map_pipeline import BASE_POWER_FILENAME, BASE_TARGET_FILENAME
from .transforms import normalized_target_to_channel_np, raw_position_features


PHASE_TARGET_FILENAME = "global_phase_targets_v8.npz"
PHASE_CALIBRATION_FILENAME = "global_phase_predictor_v8.json"
PHASE_CHECKPOINT_FILENAME = "global_phase_predictor_v8.pt"


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _extract_phase_targets(
    targets: np.ndarray,
    base_targets: np.ndarray,
    indices: np.ndarray,
    *,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dimension = targets.shape[1]
    complex_size = dimension // 2
    phase = np.ones(len(indices), dtype=np.complex64)
    coherence = np.zeros(len(indices), dtype=np.float32)
    importance = np.zeros(len(indices), dtype=np.float64)
    valid = np.zeros(len(indices), dtype=bool)
    for start in range(0, len(indices), batch_size):
        stop = min(len(indices), start + batch_size)
        query = indices[start:stop]
        true = np.asarray(targets[query], dtype=np.float32)
        base = np.asarray(base_targets[query], dtype=np.float32)
        true_real, true_imag = true[:, :complex_size], true[:, complex_size:]
        base_real, base_imag = base[:, :complex_size], base[:, complex_size:]
        correlation_real = np.sum(
            base_real * true_real + base_imag * true_imag,
            axis=1,
            dtype=np.float64,
        )
        correlation_imag = np.sum(
            base_real * true_imag - base_imag * true_real,
            axis=1,
            dtype=np.float64,
        )
        correlation = correlation_real + 1j * correlation_imag
        true_energy = np.sum(
            true_real * true_real + true_imag * true_imag,
            axis=1,
            dtype=np.float64,
        )
        base_energy = np.sum(
            base_real * base_real + base_imag * base_imag,
            axis=1,
            dtype=np.float64,
        )
        magnitude = np.abs(correlation)
        batch_valid = (true_energy > 1e-12) & (base_energy > 1e-12) & (magnitude > 1e-12)
        local_phase = np.ones(len(query), dtype=np.complex128)
        local_phase[batch_valid] = correlation[batch_valid] / magnitude[batch_valid]
        phase[start:stop] = local_phase.astype(np.complex64)
        coherence[start:stop] = np.divide(
            magnitude,
            np.sqrt(true_energy * base_energy),
            out=np.zeros_like(magnitude),
            where=(true_energy * base_energy) > 1e-24,
        ).astype(np.float32)
        importance[start:stop] = magnitude
        valid[start:stop] = batch_valid
    return phase, coherence, importance, valid


def _phase_geometry_features(
    positions: np.ndarray,
    query_indices: np.ndarray,
    anchor_indices: np.ndarray,
    bs_position: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    query = np.asarray(positions[query_indices], dtype=np.float32)
    anchor = np.asarray(positions[anchor_indices], dtype=np.float32)
    delta = query - anchor
    horizontal = np.linalg.norm(delta[:, :2], axis=1, keepdims=True)
    distance = np.linalg.norm(delta, axis=1, keepdims=True)
    unit_xy = delta[:, :2] / np.maximum(horizontal, 1e-6)
    query_features = raw_position_features(query, bs_position)
    anchor_features = raw_position_features(anchor, bs_position)
    query_range = np.linalg.norm(query - bs_position.reshape(1, 3), axis=1)
    anchor_range = np.linalg.norm(anchor - bs_position.reshape(1, 3), axis=1)
    range_delta = (query_range - anchor_range).astype(np.float32)
    features = np.concatenate(
        [
            delta,
            horizontal,
            distance,
            unit_xy,
            np.log1p(distance),
            query_features,
            anchor_features,
            range_delta[:, None],
        ],
        axis=1,
    ).astype(np.float32)
    return features, range_delta


def _fit_normalizer(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = features.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = features.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def _normalize_unit(value: np.ndarray) -> np.ndarray:
    magnitude = np.abs(value)
    return np.divide(
        value,
        magnitude,
        out=np.ones_like(value, dtype=np.complex128),
        where=magnitude > 1e-12,
    ).astype(np.complex64)


def _blend_phase(value: np.ndarray, alpha: float) -> np.ndarray:
    return _normalize_unit((1.0 - alpha) + alpha * value)


def _phase_score(
    prediction: np.ndarray,
    target: np.ndarray,
    importance: np.ndarray,
) -> float:
    weight = np.asarray(importance, dtype=np.float64)
    agreement = np.real(np.conj(prediction) * target)
    return float(np.sum(weight * agreement) / max(np.sum(weight), 1e-30))


def _select_alpha(
    prediction: np.ndarray,
    target: np.ndarray,
    importance: np.ndarray,
) -> tuple[float, float]:
    best = (-float("inf"), 0.0)
    for alpha in np.linspace(0.0, 1.0, 21):
        score = _phase_score(_blend_phase(prediction, float(alpha)), target, importance)
        if score > best[0]:
            best = (score, float(alpha))
    return best[1], best[0]


def _fit_radial_phase(
    range_delta: np.ndarray,
    target: np.ndarray,
    importance: np.ndarray,
    *,
    k_max: float,
    k_step: float,
) -> tuple[float, complex, float]:
    candidates = np.arange(-k_max, k_max + 0.5 * k_step, k_step, dtype=np.float64)
    best_score = -float("inf")
    best_k = 0.0
    best_bias = 1.0 + 0.0j
    weighted_target = importance.astype(np.float64) * target.astype(np.complex128)
    denominator = max(float(np.sum(importance)), 1e-30)
    for start in range(0, len(candidates), 512):
        values = candidates[start : start + 512]
        resultant = np.exp(-1j * values[:, None] * range_delta[None, :]) @ weighted_target
        scores = np.abs(resultant) / denominator
        index = int(np.argmax(scores))
        if float(scores[index]) > best_score:
            best_score = float(scores[index])
            best_k = float(values[index])
            value = resultant[index]
            best_bias = complex(value / abs(value)) if abs(value) > 1e-30 else 1.0 + 0.0j
    return best_k, best_bias, best_score


def _predict_radial(range_delta: np.ndarray, k: float, bias: complex) -> np.ndarray:
    return (bias * np.exp(1j * k * range_delta)).astype(np.complex64)


def _predict_circular_idw(
    positions: np.ndarray,
    query_indices: np.ndarray,
    candidate_indices: np.ndarray,
    phase_by_position: np.ndarray,
    *,
    k: int,
) -> np.ndarray:
    neighbours, distances = nearest_training_neighbours(
        positions,
        query_indices,
        candidate_indices,
        k,
        exclude_same_index=False,
    )
    weights = 1.0 / np.maximum(distances, 1e-3) ** 2
    weights /= np.sum(weights, axis=1, keepdims=True)
    return _normalize_unit(np.sum(weights * phase_by_position[neighbours], axis=1))


class PhaseResidualFourierMLP:
    @staticmethod
    def build(input_dim: int, hidden_dim: int = 96):
        import torch
        from torch import nn

        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                frequencies = torch.tensor([0.5, 1.0, 2.0, 4.0], dtype=torch.float32)
                self.register_buffer("frequencies", frequencies)
                encoded_dim = input_dim * (1 + 2 * len(frequencies))
                self.network = nn.Sequential(
                    nn.Linear(encoded_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, 2),
                )
                with torch.no_grad():
                    self.network[-1].weight.zero_()
                    self.network[-1].bias.copy_(torch.tensor([1.0, 0.0]))

            def forward(self, value):
                angle = math.pi * value.unsqueeze(-1) * self.frequencies
                encoded = torch.cat(
                    [value, torch.sin(angle).flatten(1), torch.cos(angle).flatten(1)],
                    dim=1,
                )
                raw = self.network(encoded)
                return raw / torch.clamp(torch.linalg.vector_norm(raw, dim=1, keepdim=True), min=1e-6)

        return Model()


def _train_phase_mlp(
    features: np.ndarray,
    radial: np.ndarray,
    target: np.ndarray,
    importance: np.ndarray,
    fit_rows: np.ndarray,
    validation_rows: np.ndarray | None,
    *,
    seed: int,
    device: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    fixed_epochs: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    import torch

    _seed_everything(seed)
    feature_mean, feature_std = _fit_normalizer(features[fit_rows])
    normalized = ((features - feature_mean) / feature_std).astype(np.float32)
    residual_target = target * np.conj(radial)
    target_vector = np.stack([residual_target.real, residual_target.imag], axis=1).astype(np.float32)
    weight = importance.astype(np.float64)
    weight /= max(float(np.mean(weight[fit_rows])), 1e-30)
    weight = np.clip(weight, 0.05, 20.0).astype(np.float32)
    model = PhaseResidualFourierMLP.build(features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    def predict(rows: np.ndarray) -> np.ndarray:
        model.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, len(rows), batch_size):
                batch = torch.from_numpy(normalized[rows[start : start + batch_size]]).to(device)
                value = model(batch).cpu().numpy()
                outputs.append(value[:, 0] + 1j * value[:, 1])
        return np.concatenate(outputs).astype(np.complex64)

    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    if validation_rows is not None and len(validation_rows):
        initial = radial[validation_rows] * predict(validation_rows)
        best_score = _phase_score(initial, target[validation_rows], importance[validation_rows])
    else:
        best_score = float("nan")
    stale = 0
    run_epochs = fixed_epochs if fixed_epochs is not None else epochs
    rng = np.random.default_rng(seed)
    epoch = 0
    for epoch in range(1, run_epochs + 1):
        model.train()
        order = rng.permutation(fit_rows)
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            x = torch.from_numpy(normalized[rows]).to(device)
            y = torch.from_numpy(target_vector[rows]).to(device)
            w = torch.from_numpy(weight[rows]).to(device)
            prediction = model(x)
            loss = torch.sum(w * (1.0 - torch.sum(prediction * y, dim=1))) / torch.sum(w)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        if validation_rows is not None and len(validation_rows):
            phase_prediction = radial[validation_rows] * predict(validation_rows)
            score = _phase_score(
                phase_prediction,
                target[validation_rows],
                importance[validation_rows],
            )
            if score > best_score + 1e-6:
                best_score = score
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
            if stale >= patience:
                break
    if validation_rows is not None:
        model.load_state_dict(best_state)
    result = {
        "best_epoch": int(best_epoch if validation_rows is not None else run_epochs),
        "epochs_ran": int(epoch if run_epochs else 0),
        "best_validation_weighted_circular_cosine": float(best_score),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "state_dict": model.state_dict(),
    }
    return model, result


def _predict_mlp(
    model: Any,
    features: np.ndarray,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    *,
    device: str,
    batch_size: int,
) -> np.ndarray:
    import torch

    normalized = ((features - feature_mean) / feature_std).astype(np.float32)
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(normalized[start : start + batch_size]).to(device)
            value = model(batch).cpu().numpy()
            outputs.append(value[:, 0] + 1j * value[:, 1])
    return np.concatenate(outputs).astype(np.complex64)


def fit_global_phase_predictors(
    work_dir: Path,
    *,
    seed: int,
    permutation_seed: int,
    device_requested: str,
    inner_validation_fraction: float,
    k_max: float,
    k_step: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
) -> dict[str, Any]:
    import torch

    work_dir = work_dir.resolve()
    outputs = [PHASE_TARGET_FILENAME, PHASE_CALIBRATION_FILENAME, PHASE_CHECKPOINT_FILENAME]
    existing = [name for name in outputs if (work_dir / name).exists()]
    if existing:
        raise FileExistsError(f"global-phase artifacts already exist: {existing}")
    manifest, split, positions, targets, _, _ = _training_arrays(work_dir)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    if np.intersect1d(train_indices, val_indices).size:
        raise RuntimeError("training and validation indices overlap")
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    train_phase, train_coherence, train_importance, train_valid = _extract_phase_targets(
        targets, base_targets, train_indices
    )
    val_phase, val_coherence, val_importance, val_valid = _extract_phase_targets(
        targets, base_targets, val_indices
    )
    phase_by_position = np.ones(len(positions), dtype=np.complex64)
    phase_by_position[train_indices] = train_phase
    np.savez(
        work_dir / PHASE_TARGET_FILENAME,
        train_indices=train_indices,
        validation_indices=val_indices,
        train_phase=train_phase,
        train_coherence=train_coherence,
        train_importance=train_importance,
        train_valid=train_valid,
        validation_phase=val_phase,
        validation_coherence=val_coherence,
        validation_importance=val_importance,
        validation_valid=val_valid,
    )

    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    train_anchor, _ = nearest_training_neighbours(
        positions, train_indices, train_indices, 1, exclude_same_index=True
    )
    train_features, train_range_delta = _phase_geometry_features(
        positions, train_indices, train_anchor[:, 0], bs_position
    )
    valid_rows = np.flatnonzero(train_valid)
    rng = np.random.default_rng(seed)
    shuffled_rows = rng.permutation(valid_rows)
    inner_validation_size = max(1, int(round(len(valid_rows) * inner_validation_fraction)))
    inner_validation_rows = np.sort(shuffled_rows[:inner_validation_size])
    inner_fit_rows = np.sort(shuffled_rows[inner_validation_size:])
    if not len(inner_fit_rows):
        raise RuntimeError("inner fit split is empty")

    radial_k, radial_bias, radial_train_score = _fit_radial_phase(
        train_range_delta[inner_fit_rows],
        train_phase[inner_fit_rows],
        train_importance[inner_fit_rows],
        k_max=k_max,
        k_step=k_step,
    )
    inner_radial_all = _predict_radial(train_range_delta, radial_k, radial_bias)
    radial_alpha, radial_validation_score = _select_alpha(
        inner_radial_all[inner_validation_rows],
        train_phase[inner_validation_rows],
        train_importance[inner_validation_rows],
    )

    idw_candidates = train_indices[inner_fit_rows]
    idw_trials = []
    best_idw = (-float("inf"), 1, 0.0)
    for k in (1, 2, 4, 8, 16, 32):
        if k > len(idw_candidates):
            continue
        prediction = _predict_circular_idw(
            positions,
            train_indices[inner_validation_rows],
            idw_candidates,
            phase_by_position,
            k=k,
        )
        alpha, score = _select_alpha(
            prediction,
            train_phase[inner_validation_rows],
            train_importance[inner_validation_rows],
        )
        idw_trials.append({"k": k, "alpha": alpha, "weighted_circular_cosine": score})
        if score > best_idw[0]:
            best_idw = (score, k, alpha)

    device = resolve_device(device_requested)
    inner_model, inner_model_result = _train_phase_mlp(
        train_features,
        inner_radial_all,
        train_phase,
        train_importance,
        inner_fit_rows,
        inner_validation_rows,
        seed=seed,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        patience=patience,
    )
    inner_residual_prediction = _predict_mlp(
        inner_model,
        train_features[inner_validation_rows],
        inner_model_result["feature_mean"],
        inner_model_result["feature_std"],
        device=device,
        batch_size=batch_size,
    )
    inner_mlp_phase = inner_radial_all[inner_validation_rows] * inner_residual_prediction
    mlp_alpha, mlp_validation_score = _select_alpha(
        inner_mlp_phase,
        train_phase[inner_validation_rows],
        train_importance[inner_validation_rows],
    )

    full_radial_k, full_radial_bias, full_radial_score = _fit_radial_phase(
        train_range_delta[valid_rows],
        train_phase[valid_rows],
        train_importance[valid_rows],
        k_max=k_max,
        k_step=k_step,
    )
    full_radial = _predict_radial(train_range_delta, full_radial_k, full_radial_bias)
    selected_epochs = int(inner_model_result["best_epoch"])
    final_model, final_model_result = _train_phase_mlp(
        train_features,
        full_radial,
        train_phase,
        train_importance,
        valid_rows,
        None,
        seed=seed,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        patience=patience,
        fixed_epochs=selected_epochs,
    )

    permutation = np.random.default_rng(permutation_seed).permutation(valid_rows)
    shuffled_phase = train_phase.copy()
    shuffled_phase[valid_rows] = train_phase[permutation]
    shuffled_k, shuffled_bias, shuffled_radial_score = _fit_radial_phase(
        train_range_delta[valid_rows],
        shuffled_phase[valid_rows],
        train_importance[valid_rows],
        k_max=k_max,
        k_step=k_step,
    )
    shuffled_radial = _predict_radial(train_range_delta, shuffled_k, shuffled_bias)
    shuffled_model, shuffled_model_result = _train_phase_mlp(
        train_features,
        shuffled_radial,
        shuffled_phase,
        train_importance,
        valid_rows,
        None,
        seed=seed,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        patience=patience,
        fixed_epochs=selected_epochs,
    )

    checkpoint = {
        "model_kind": "physics_residual_global_phase_v8",
        "seed": seed,
        "permutation_seed": permutation_seed,
        "feature_dim": int(train_features.shape[1]),
        "feature_mean": final_model_result["feature_mean"],
        "feature_std": final_model_result["feature_std"],
        "state_dict": final_model.state_dict(),
        "shuffled_feature_mean": shuffled_model_result["feature_mean"],
        "shuffled_feature_std": shuffled_model_result["feature_std"],
        "shuffled_state_dict": shuffled_model.state_dict(),
        "radial_k": full_radial_k,
        "radial_bias": np.asarray([full_radial_bias.real, full_radial_bias.imag], dtype=np.float32),
        "shuffled_radial_k": shuffled_k,
        "shuffled_radial_bias": np.asarray([shuffled_bias.real, shuffled_bias.imag], dtype=np.float32),
        "idw_k": int(best_idw[1]),
        "idw_alpha": float(best_idw[2]),
        "radial_alpha": float(radial_alpha),
        "mlp_alpha": float(mlp_alpha),
        "selected_epochs": selected_epochs,
        "valid_train_indices": train_indices[valid_rows],
        "train_phase": train_phase,
        "bs_position": bs_position,
    }
    torch.save(checkpoint, work_dir / PHASE_CHECKPOINT_FILENAME)
    result = {
        "completed_at": utc_now(),
        "fit_scope": "phase predictor and all hyperparameters use training positions only",
        "outer_validation_target_usage": "diagnostics saved but never used for fitting or selection",
        "train_samples": int(len(train_indices)),
        "valid_train_phase_samples": int(np.sum(train_valid)),
        "valid_validation_phase_samples": int(np.sum(val_valid)),
        "inner_fit_samples": int(len(inner_fit_rows)),
        "inner_validation_samples": int(len(inner_validation_rows)),
        "phase_target_coherence": {
            "train_mean": float(np.mean(train_coherence[train_valid])),
            "train_median": float(np.median(train_coherence[train_valid])),
            "validation_mean_diagnostic_only": float(np.mean(val_coherence[val_valid])),
            "validation_median_diagnostic_only": float(np.median(val_coherence[val_valid])),
        },
        "idw": {
            "trials": idw_trials,
            "selected_k": int(best_idw[1]),
            "selected_alpha": float(best_idw[2]),
            "best_inner_validation_weighted_circular_cosine": float(best_idw[0]),
        },
        "radial": {
            "inner_k": radial_k,
            "inner_bias": [radial_bias.real, radial_bias.imag],
            "inner_fit_resultant": radial_train_score,
            "selected_alpha": radial_alpha,
            "inner_validation_weighted_circular_cosine": radial_validation_score,
            "full_k": full_radial_k,
            "full_bias": [full_radial_bias.real, full_radial_bias.imag],
            "full_training_resultant": full_radial_score,
        },
        "physics_residual_mlp": {
            "selected_epochs": selected_epochs,
            "epochs_ran_inner": int(inner_model_result["epochs_ran"]),
            "inner_best_raw_weighted_circular_cosine": float(
                inner_model_result["best_validation_weighted_circular_cosine"]
            ),
            "selected_alpha": mlp_alpha,
            "inner_validation_weighted_circular_cosine": mlp_validation_score,
        },
        "shuffled_control": {
            "radial_k": shuffled_k,
            "radial_bias": [shuffled_bias.real, shuffled_bias.imag],
            "training_resultant": shuffled_radial_score,
            "selected_epochs_matched": selected_epochs,
        },
        "device": device,
        "checkpoint": str(work_dir / PHASE_CHECKPOINT_FILENAME),
        "evidence_level": "exploratory_single_outer_split",
    }
    save_json(work_dir / PHASE_CALIBRATION_FILENAME, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def evaluate_global_phase_predictors(
    work_dir: Path,
    *,
    device_requested: str,
    batch_size: int,
    limit: int,
) -> dict[str, dict[str, Any]]:
    import torch

    work_dir = work_dir.resolve()
    manifest, split, positions, targets, _, delay_indices = _training_arrays(work_dir)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    if limit > 0:
        val_indices = val_indices[:limit]
    checkpoint = torch.load(
        work_dir / PHASE_CHECKPOINT_FILENAME,
        map_location="cpu",
        weights_only=False,
    )
    phase_data = np.load(work_dir / PHASE_TARGET_FILENAME, allow_pickle=False)
    train_phase = np.asarray(phase_data["train_phase"], dtype=np.complex64)
    phase_by_position = np.ones(len(positions), dtype=np.complex64)
    phase_by_position[train_indices] = train_phase
    valid_train_indices = np.asarray(checkpoint["valid_train_indices"], dtype=np.int64)
    bs_position = np.asarray(checkpoint["bs_position"], dtype=np.float32)
    val_anchor, _ = nearest_training_neighbours(
        positions, val_indices, train_indices, 1, exclude_same_index=False
    )
    val_features, val_range_delta = _phase_geometry_features(
        positions, val_indices, val_anchor[:, 0], bs_position
    )

    idw = _predict_circular_idw(
        positions,
        val_indices,
        valid_train_indices,
        phase_by_position,
        k=int(checkpoint["idw_k"]),
    )
    idw = _blend_phase(idw, float(checkpoint["idw_alpha"]))
    radial_bias_value = np.asarray(checkpoint["radial_bias"], dtype=np.float32)
    radial_bias = complex(float(radial_bias_value[0]), float(radial_bias_value[1]))
    radial = _predict_radial(val_range_delta, float(checkpoint["radial_k"]), radial_bias)
    radial = _blend_phase(radial, float(checkpoint["radial_alpha"]))

    device = resolve_device(device_requested)
    model = PhaseResidualFourierMLP.build(int(checkpoint["feature_dim"])).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    residual = _predict_mlp(
        model,
        val_features,
        np.asarray(checkpoint["feature_mean"], dtype=np.float32),
        np.asarray(checkpoint["feature_std"], dtype=np.float32),
        device=device,
        batch_size=batch_size,
    )
    raw_radial = _predict_radial(val_range_delta, float(checkpoint["radial_k"]), radial_bias)
    mlp = _blend_phase(raw_radial * residual, float(checkpoint["mlp_alpha"]))

    shuffled_bias_value = np.asarray(checkpoint["shuffled_radial_bias"], dtype=np.float32)
    shuffled_bias = complex(
        float(shuffled_bias_value[0]), float(shuffled_bias_value[1])
    )
    shuffled_model = PhaseResidualFourierMLP.build(int(checkpoint["feature_dim"])).to(device)
    shuffled_model.load_state_dict(checkpoint["shuffled_state_dict"])
    shuffled_residual = _predict_mlp(
        shuffled_model,
        val_features,
        np.asarray(checkpoint["shuffled_feature_mean"], dtype=np.float32),
        np.asarray(checkpoint["shuffled_feature_std"], dtype=np.float32),
        device=device,
        batch_size=batch_size,
    )
    shuffled_radial = _predict_radial(
        val_range_delta, float(checkpoint["shuffled_radial_k"]), shuffled_bias
    )
    shuffled = _blend_phase(
        shuffled_radial * shuffled_residual, float(checkpoint["mlp_alpha"])
    )
    phase_predictions = {
        "v2-reference": np.ones(len(val_indices), dtype=np.complex64),
        "circular-idw": idw,
        "radial-physics": radial,
        "physics-residual-mlp": mlp,
        "physics-residual-mlp-shuffled": shuffled,
    }

    validation_phase, _, validation_importance, validation_valid = _extract_phase_targets(
        targets,
        np.load(work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False),
        val_indices,
    )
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
            f"evaluate deployable global phase {stop}/{len(val_indices)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    calibration = json.loads((work_dir / PHASE_CALIBRATION_FILENAME).read_text("utf-8"))
    results: dict[str, dict[str, Any]] = {}
    for name, metrics in metric_sets.items():
        phase = phase_predictions[name]
        valid = validation_valid
        unweighted = float(
            np.mean(np.real(np.conj(phase[valid]) * validation_phase[valid]))
        )
        weighted = _phase_score(
            phase[valid], validation_phase[valid], validation_importance[valid]
        )
        result = metrics.compute()
        result.update(
            {
                "method": f"deployable-global-phase-v8-{name}",
                "completed_at": utc_now(),
                "validation_indices_count": int(len(val_indices)),
                "candidate_scope": "training split only",
                "outer_validation_target_usage": "evaluation only; never used for fitting or selection",
                "validation_phase_circular_cosine": unweighted,
                "validation_phase_importance_weighted_circular_cosine": weighted,
                "selected_idw_k": int(checkpoint["idw_k"]),
                "selected_idw_alpha": float(checkpoint["idw_alpha"]),
                "selected_radial_alpha": float(checkpoint["radial_alpha"]),
                "selected_mlp_alpha": float(checkpoint["mlp_alpha"]),
                "selected_mlp_epochs": int(checkpoint["selected_epochs"]),
                "radial_k": float(checkpoint["radial_k"]),
                "evidence_level": "exploratory_single_outer_split",
                "elapsed_seconds": time.time() - started,
            }
        )
        output = work_dir / f"metrics_{result['method']}.json"
        if output.exists():
            raise FileExistsError(f"{output} already exists; refusing to overwrite")
        save_json(output, result)
        results[name] = result
    print(json.dumps({"calibration": calibration, "metrics": results}, ensure_ascii=False, indent=2))
    return results
