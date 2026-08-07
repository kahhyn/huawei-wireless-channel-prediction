from __future__ import annotations

import copy
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Iterable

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
from .pipeline import _required_source_paths, resolve_device, save_json, utc_now
from .pointcloud_gate_pipeline import POINTCLOUD_FEATURE_FILENAME, _basic_geometry
from .robust_map_pipeline import BASE_POWER_FILENAME, BASE_TARGET_FILENAME
from .transforms import (
    M_H,
    M_P,
    M_V,
    N_SC,
    N_UE,
    channel_to_grid_np,
    grid_to_channel_np,
    normalized_target_to_channel_np,
    raw_position_features,
    real_vector_to_complex_crop,
)


CHECKPOINT_FILENAME = "bounded_pas_predictor_v12.pt"
CALIBRATION_FILENAME = "bounded_pas_predictor_v12.json"
SUMMARY_FILENAME = "bounded_pas_predictor_v12_report.json"
METHODS = ("basic-mask", "pointcloud-mask", "pointcloud-mask-shuffled")


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BoundedPASMaskMLP:
    """Factory namespace kept import-light for non-neural commands."""

    @staticmethod
    def build(
        input_dim: int,
        *,
        hidden_dim: int,
        hidden_layers: int,
        lower_bound: float,
        upper_bound: float,
    ) -> Any:
        import torch
        from torch import nn

        if not 0.0 < lower_bound < 1.0 < upper_bound:
            raise ValueError("mask bounds must satisfy 0 < lower < 1 < upper")

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                layers: list[nn.Module] = []
                width = input_dim
                for _ in range(hidden_layers):
                    layers.extend([nn.Linear(width, hidden_dim), nn.SiLU()])
                    width = hidden_dim
                self.backbone = nn.Sequential(*layers)
                self.head = nn.Linear(width, M_V * M_H)
                identity_probability = (1.0 - lower_bound) / (
                    upper_bound - lower_bound
                )
                identity_logit = math.log(
                    identity_probability / (1.0 - identity_probability)
                )
                self.register_buffer(
                    "identity_logit",
                    torch.tensor(identity_logit, dtype=torch.float32),
                )
                with torch.no_grad():
                    self.head.weight.zero_()
                    self.head.bias.zero_()

            def forward(self, value: Any) -> Any:
                raw = self.head(self.backbone(value))
                return lower_bound + (upper_bound - lower_bound) * torch.sigmoid(
                    raw + self.identity_logit
                )

        return _Model()


def _v10_phase_scale(
    work_dir: Path,
    positions: np.ndarray,
    train_indices: np.ndarray,
    query_indices: np.ndarray,
    bs_position: np.ndarray,
    *,
    exclude_same_index: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    checkpoint = np.load(
        work_dir / CONFIDENCE_MODEL_FILENAME, allow_pickle=False
    )
    anchor, _ = nearest_training_neighbours(
        positions,
        query_indices,
        train_indices,
        1,
        exclude_same_index=exclude_same_index,
    )
    basic, range_delta = _basic_geometry(
        positions, query_indices, anchor[:, 0], bs_position
    )
    pointcloud = np.load(
        work_dir / POINTCLOUD_FEATURE_FILENAME, allow_pickle=False
    )["features"]
    point = np.asarray(
        pointcloud[query_indices][:, POINTCLOUD_COLUMNS], dtype=np.float32
    )
    combined = np.concatenate([basic, point], axis=1).astype(np.float32)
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
    return phase, scale.astype(np.float32), anchor[:, 0]


def _complex_crops(
    rows: np.ndarray,
    target_vectors: np.ndarray,
    target_log_rms: np.ndarray,
) -> np.ndarray:
    crop = real_vector_to_complex_crop(
        np.asarray(target_vectors[rows], dtype=np.float32),
        int(target_vectors.shape[1] // (2 * M_P * M_V * M_H * N_UE)),
    ).astype(np.complex64)
    crop *= np.power(
        10.0, np.asarray(target_log_rms[rows], dtype=np.float32)
    ).reshape(-1, 1, 1, 1, 1, 1)
    return crop


def _base_pas_features(
    rows: np.ndarray,
    base_targets: np.ndarray,
    base_power: np.ndarray,
    phase_by_index: np.ndarray,
    scale_by_index: np.ndarray,
    *,
    batch_size: int = 64,
) -> np.ndarray:
    output = np.empty((len(rows), M_V * M_H), dtype=np.float32)
    for start in range(0, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        query = rows[start:stop]
        crop = _complex_crops(query, base_targets, base_power)
        crop *= phase_by_index[query, None, None, None, None, None]
        crop *= scale_by_index[query, None, None, None, None, None]
        power = np.sum(np.abs(crop) ** 2, axis=(1, 4, 5), dtype=np.float64)
        mean = np.mean(power, axis=(1, 2), keepdims=True)
        normalized = power / np.maximum(mean, 1e-30)
        output[start:stop] = np.log1p(normalized).reshape(len(query), -1)
    if not np.isfinite(output).all():
        raise ValueError("base PAS features contain NaN or Inf")
    return output


def _feature_matrix(
    positions: np.ndarray,
    query_indices: np.ndarray,
    anchor_indices: np.ndarray,
    bs_position: np.ndarray,
    pointcloud_features: np.ndarray,
    base_pas_features: np.ndarray,
    *,
    point_permutation: np.ndarray | None,
) -> np.ndarray:
    raw = raw_position_features(positions[query_indices], bs_position)
    basic, _ = _basic_geometry(
        positions, query_indices, anchor_indices, bs_position
    )
    point = np.asarray(
        pointcloud_features[query_indices][:, POINTCLOUD_COLUMNS], dtype=np.float32
    )
    if point_permutation is not None:
        point = point[np.asarray(point_permutation, dtype=np.int64)]
    value = np.concatenate([raw, basic, point, base_pas_features], axis=1).astype(
        np.float32
    )
    if not np.isfinite(value).all():
        raise ValueError("bounded PAS features contain NaN or Inf")
    return value


def _normalizer(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(features, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(features, axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def _normalized(features: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((features - mean) / std).astype(np.float32)


def _torch_crop_statistics(
    prediction: Any,
    target: Any,
    mask: Any,
    delay_indices: np.ndarray,
) -> dict[str, Any]:
    import torch

    corrected = prediction * mask.reshape(-1, 1, M_V, M_H, 1, 1)
    target_energy_by_position = torch.sum(
        torch.abs(target) ** 2, dim=(1, 2, 3, 4, 5)
    )
    error_by_position = torch.sum(
        torch.abs(corrected - target) ** 2, dim=(1, 2, 3, 4, 5)
    )
    base_error_by_position = torch.sum(
        torch.abs(prediction - target) ** 2, dim=(1, 2, 3, 4, 5)
    )
    position_valid = target_energy_by_position > 1e-20
    safe_position_energy = torch.clamp(target_energy_by_position, min=1e-20)
    position_nmse = torch.where(
        position_valid,
        error_by_position / safe_position_energy,
        torch.zeros_like(error_by_position),
    )
    base_position_nmse = torch.where(
        position_valid,
        base_error_by_position / safe_position_energy,
        torch.zeros_like(base_error_by_position),
    )
    global_nmse = torch.sum(error_by_position) / torch.clamp(
        torch.sum(target_energy_by_position), min=1e-20
    )
    base_global_nmse = torch.sum(base_error_by_position) / torch.clamp(
        torch.sum(target_energy_by_position), min=1e-20
    )

    # PAS and PDP cosines are invariant to a common per-position scale.  Bring
    # weak and strong channels to a similar numerical range before forming
    # power-squared norms; otherwise float32 can underflow for weak positions.
    elements_per_position = target[0].numel()
    prediction_energy_by_position = torch.sum(
        torch.abs(prediction) ** 2, dim=(1, 2, 3, 4, 5)
    )
    # A zero target can still have a nonzero prediction.  Scaling only by the
    # target floor would inflate that prediction enough to overflow power^2.
    # Use the larger fixed reference energy; detach keeps this a numerical
    # re-scaling rather than another optimization path.
    spectral_reference_energy = torch.maximum(
        target_energy_by_position, prediction_energy_by_position
    ).detach()
    spectral_scale = torch.sqrt(
        torch.clamp(
            spectral_reference_energy / float(elements_per_position), min=1e-30
        )
    ).reshape(-1, 1, 1, 1, 1, 1)
    corrected_spectral = corrected / spectral_scale
    target_spectral = target / spectral_scale

    full_shape = (*corrected_spectral.shape[:-1], N_SC)
    corrected_full = torch.zeros(
        full_shape, dtype=corrected.dtype, device=corrected.device
    )
    target_full = torch.zeros(
        full_shape, dtype=target.dtype, device=target.device
    )
    index = torch.as_tensor(delay_indices, dtype=torch.long, device=corrected.device)
    corrected_full.index_copy_(-1, index, corrected_spectral)
    target_full.index_copy_(-1, index, target_spectral)
    corrected_frequency = torch.fft.fft(corrected_full, dim=-1, norm="ortho")
    target_frequency = torch.fft.fft(target_full, dim=-1, norm="ortho")
    corrected_pas = torch.sum(torch.abs(corrected_frequency) ** 2, dim=1)
    target_pas = torch.sum(torch.abs(target_frequency) ** 2, dim=1)
    corrected_pas = corrected_pas.permute(0, 3, 4, 1, 2).reshape(-1, M_V * M_H)
    target_pas = target_pas.permute(0, 3, 4, 1, 2).reshape(-1, M_V * M_H)
    pas_numerator = torch.sum(corrected_pas * target_pas, dim=1)
    corrected_pas_norm2 = torch.sum(corrected_pas**2, dim=1)
    target_pas_norm2 = torch.sum(target_pas**2, dim=1)
    pas_norm_product = corrected_pas_norm2 * target_pas_norm2
    # Clamp before sqrt.  sqrt(0) has an infinite derivative even when a
    # later torch.where selects the explicit zero-vector convention.
    pas_denominator = torch.sqrt(torch.clamp(pas_norm_product, min=1e-30))
    pas_cosine = torch.where(
        pas_norm_product > 0,
        pas_numerator / pas_denominator,
        torch.where(
            (corrected_pas_norm2 == 0) & (target_pas_norm2 == 0),
            torch.ones_like(pas_denominator),
            torch.zeros_like(pas_denominator),
        ),
    )

    corrected_grid = torch.fft.ifft2(
        corrected_spectral, dim=(2, 3), norm="ortho"
    )
    target_grid = torch.fft.ifft2(target_spectral, dim=(2, 3), norm="ortho")
    corrected_pdp = (torch.abs(corrected_grid) ** 2).reshape(-1, corrected.shape[-1])
    target_pdp = (torch.abs(target_grid) ** 2).reshape(-1, target.shape[-1])
    pdp_numerator = torch.sum(corrected_pdp * target_pdp, dim=1)
    corrected_pdp_norm2 = torch.sum(corrected_pdp**2, dim=1)
    target_pdp_norm2 = torch.sum(target_pdp**2, dim=1)
    pdp_norm_product = corrected_pdp_norm2 * target_pdp_norm2
    pdp_denominator = torch.sqrt(torch.clamp(pdp_norm_product, min=1e-30))
    pdp_cosine = torch.where(
        pdp_norm_product > 0,
        pdp_numerator / pdp_denominator,
        torch.where(
            (corrected_pdp_norm2 == 0) & (target_pdp_norm2 == 0),
            torch.ones_like(pdp_denominator),
            torch.zeros_like(pdp_denominator),
        ),
    )
    pas_mean = torch.mean(torch.clamp(pas_cosine, 0.0, 1.0))
    pdp_mean = torch.mean(torch.clamp(pdp_cosine, 0.0, 1.0))
    composite = 0.4 * pas_mean + 0.4 * pdp_mean + 0.2 / (1.0 + global_nmse)
    return {
        "corrected": corrected,
        "pas_mean": pas_mean,
        "pdp_mean": pdp_mean,
        "global_nmse": global_nmse,
        "base_global_nmse": base_global_nmse,
        "position_nmse": position_nmse,
        "base_position_nmse": base_position_nmse,
        "position_valid": position_valid,
        "target_energy": target_energy_by_position,
        "error_energy": error_by_position,
        "composite": composite,
    }


def _batch_crops(
    rows: np.ndarray,
    targets: np.ndarray,
    true_power: np.ndarray,
    base_targets: np.ndarray,
    base_power: np.ndarray,
    phase_by_index: np.ndarray,
    scale_by_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    target = _complex_crops(rows, targets, true_power)
    prediction = _complex_crops(rows, base_targets, base_power)
    prediction *= phase_by_index[rows, None, None, None, None, None]
    prediction *= scale_by_index[rows, None, None, None, None, None]
    return prediction, target


def _iter_batches(
    rows: np.ndarray, batch_size: int, rng: np.random.Generator | None
) -> Iterable[np.ndarray]:
    order = rows.copy()
    if rng is not None:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        yield order[start : start + batch_size]


def _train_epoch(
    model: Any,
    optimizer: Any,
    rows: np.ndarray,
    features_by_index: np.ndarray,
    arrays: tuple[np.ndarray, ...],
    delay_indices: np.ndarray,
    *,
    batch_size: int,
    device: str,
    rng: np.random.Generator,
    nmse_guard_weight: float,
    identity_weight: float,
) -> float:
    import torch

    model.train()
    losses = []
    for batch in _iter_batches(rows, batch_size, rng):
        prediction, target = _batch_crops(batch, *arrays)
        x = torch.from_numpy(features_by_index[batch]).to(device)
        prediction_tensor = torch.from_numpy(prediction).to(device)
        target_tensor = torch.from_numpy(target).to(device)
        mask = model(x)
        stats = _torch_crop_statistics(
            prediction_tensor, target_tensor, mask, delay_indices
        )
        global_excess = torch.relu(
            stats["global_nmse"] - stats["base_global_nmse"]
        )
        position_excess_values = torch.relu(
            stats["position_nmse"] - stats["base_position_nmse"]
        )
        valid_weight = stats["position_valid"].to(position_excess_values.dtype)
        position_excess = torch.sum(position_excess_values * valid_weight) / torch.clamp(
            torch.sum(valid_weight), min=1.0
        )
        identity_penalty = torch.mean(torch.log(mask) ** 2)
        loss = (
            -stats["composite"]
            + nmse_guard_weight * (global_excess + position_excess)
            + identity_weight * identity_penalty
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("bounded PAS training loss is NaN or Inf")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def _evaluate_crop(
    model: Any,
    rows: np.ndarray,
    features_by_index: np.ndarray,
    arrays: tuple[np.ndarray, ...],
    delay_indices: np.ndarray,
    *,
    batch_size: int,
    device: str,
) -> dict[str, float]:
    import torch

    model.eval()
    pas_sum = pdp_sum = error_sum = target_sum = base_error_sum = 0.0
    pas_count = pdp_count = 0
    position_nmse: list[float] = []
    base_position_nmse: list[float] = []
    mask_values: list[np.ndarray] = []
    with torch.no_grad():
        for batch in _iter_batches(rows, batch_size, None):
            prediction, target = _batch_crops(batch, *arrays)
            x = torch.from_numpy(features_by_index[batch]).to(device)
            prediction_tensor = torch.from_numpy(prediction).to(device)
            target_tensor = torch.from_numpy(target).to(device)
            mask = model(x)
            stats = _torch_crop_statistics(
                prediction_tensor, target_tensor, mask, delay_indices
            )
            batch_pas_count = len(batch) * N_UE * N_SC
            batch_pdp_count = len(batch) * M_P * M_V * M_H * N_UE
            pas_sum += float(stats["pas_mean"].cpu()) * batch_pas_count
            pdp_sum += float(stats["pdp_mean"].cpu()) * batch_pdp_count
            pas_count += batch_pas_count
            pdp_count += batch_pdp_count
            error_sum += float(torch.sum(stats["error_energy"]).cpu())
            target_sum += float(torch.sum(stats["target_energy"]).cpu())
            base_error_sum += float(
                torch.sum(
                    stats["base_position_nmse"] * stats["target_energy"]
                ).cpu()
            )
            valid = stats["position_valid"].cpu().numpy().astype(bool)
            position_nmse.extend(
                stats["position_nmse"].cpu().numpy()[valid].tolist()
            )
            base_position_nmse.extend(
                stats["base_position_nmse"].cpu().numpy()[valid].tolist()
            )
            mask_values.append(mask.cpu().numpy())
    pas = pas_sum / max(pas_count, 1)
    pdp = pdp_sum / max(pdp_count, 1)
    nmse = error_sum / max(target_sum, 1e-30)
    base_nmse = base_error_sum / max(target_sum, 1e-30)
    masks = np.concatenate(mask_values, axis=0)
    return {
        "crop_PAS_cosine": pas,
        "crop_PDP_cosine": pdp,
        "crop_global_NMSE": nmse,
        "crop_base_global_NMSE": base_nmse,
        "crop_composite_score": 0.4 * pas + 0.4 * pdp + 0.2 / (1.0 + nmse),
        "crop_position_NMSE_q90": float(np.quantile(position_nmse, 0.9)),
        "crop_base_position_NMSE_q90": float(
            np.quantile(base_position_nmse, 0.9)
        ),
        "mask_mean": float(np.mean(masks)),
        "mask_min": float(np.min(masks)),
        "mask_max": float(np.max(masks)),
    }


def _fit_method(
    method: str,
    raw_features: np.ndarray,
    train_rows: np.ndarray,
    inner_fit_rows: np.ndarray,
    inner_validation_rows: np.ndarray,
    arrays: tuple[np.ndarray, ...],
    delay_indices: np.ndarray,
    *,
    seed: int,
    lower_bound: float,
    upper_bound: float,
    hidden_dim: int,
    hidden_layers: int,
    learning_rate: float,
    weight_decay: float,
    epochs: int,
    patience: int,
    batch_size: int,
    device: str,
    nmse_guard_weight: float,
    identity_weight: float,
    nmse_tolerance: float,
    q90_ratio_ceiling: float,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    import torch

    mean, std = _normalizer(raw_features[train_rows])
    normalized = np.zeros_like(raw_features, dtype=np.float32)
    normalized[train_rows] = _normalized(raw_features[train_rows], mean, std)
    _seed_everything(seed)
    model = BoundedPASMaskMLP.build(
        raw_features.shape[1],
        hidden_dim=hidden_dim,
        hidden_layers=hidden_layers,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    baseline = _evaluate_crop(
        model,
        inner_validation_rows,
        normalized,
        arrays,
        delay_indices,
        batch_size=batch_size,
        device=device,
    )
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_metrics = baseline
    history: list[dict[str, Any]] = [
        {"epoch": 0, "training_loss": None, **baseline, "eligible": True}
    ]
    stale = 0
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        training_loss = _train_epoch(
            model,
            optimizer,
            inner_fit_rows,
            normalized,
            arrays,
            delay_indices,
            batch_size=batch_size,
            device=device,
            rng=rng,
            nmse_guard_weight=nmse_guard_weight,
            identity_weight=identity_weight,
        )
        metrics = _evaluate_crop(
            model,
            inner_validation_rows,
            normalized,
            arrays,
            delay_indices,
            batch_size=batch_size,
            device=device,
        )
        eligible = (
            metrics["crop_global_NMSE"]
            <= baseline["crop_global_NMSE"] + nmse_tolerance
            and metrics["crop_position_NMSE_q90"]
            <= baseline["crop_position_NMSE_q90"] * q90_ratio_ceiling
        )
        history.append(
            {
                "epoch": epoch,
                "training_loss": training_loss,
                **metrics,
                "eligible": eligible,
            }
        )
        if eligible and metrics["crop_composite_score"] > (
            best_metrics["crop_composite_score"] + 1e-7
        ):
            best_epoch = epoch
            best_metrics = metrics
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        print(
            f"fit bounded PAS {method} epoch={epoch}/{epochs} "
            f"loss={training_loss:.6f} val_score={metrics['crop_composite_score']:.6f} "
            f"val_nmse={metrics['crop_global_NMSE']:.6f} best_epoch={best_epoch}",
            flush=True,
        )
        if stale >= patience:
            break

    # Refit on every outer-training position for the validation-selected budget.
    _seed_everything(seed)
    final_model = BoundedPASMaskMLP.build(
        raw_features.shape[1],
        hidden_dim=hidden_dim,
        hidden_layers=hidden_layers,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    ).to(device)
    final_optimizer = torch.optim.AdamW(
        final_model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    full_rng = np.random.default_rng(seed)
    for _ in range(best_epoch):
        _train_epoch(
            final_model,
            final_optimizer,
            train_rows,
            normalized,
            arrays,
            delay_indices,
            batch_size=batch_size,
            device=device,
            rng=full_rng,
            nmse_guard_weight=nmse_guard_weight,
            identity_weight=identity_weight,
        )
    # The selected inner checkpoint is retained only as diagnostic provenance;
    # outer evaluation always uses the full-training refit.
    del best_state
    result = {
        "method": method,
        "selected_epochs": best_epoch,
        "epochs_ran_inner": len(history) - 1,
        "inner_validation_identity": baseline,
        "inner_validation_selected": best_metrics,
        "parameter_count": int(sum(p.numel() for p in final_model.parameters())),
        "history": history,
    }
    return final_model.state_dict(), result, mean, std


def fit_bounded_pas_predictor(
    work_dir: Path,
    *,
    seed: int,
    permutation_seed: int,
    inner_validation_fraction: float,
    lower_bound: float,
    upper_bound: float,
    hidden_dim: int,
    hidden_layers: int,
    learning_rate: float,
    weight_decay: float,
    epochs: int,
    patience: int,
    batch_size: int,
    device: str,
    nmse_guard_weight: float,
    identity_weight: float,
    nmse_tolerance: float,
    q90_ratio_ceiling: float,
    max_train_samples: int,
) -> dict[str, Any]:
    import torch

    work_dir = work_dir.resolve()
    fit_outputs = [
        CHECKPOINT_FILENAME,
        CALIBRATION_FILENAME,
        *(f"bounded_pas_predictor_v12_{method}_history.csv" for method in METHODS),
    ]
    for filename in fit_outputs:
        if (work_dir / filename).exists():
            raise FileExistsError(f"refusing to overwrite {work_dir / filename}")
    device = resolve_device(device)
    manifest, split, positions, targets, true_power, delay_indices = _training_arrays(
        work_dir
    )
    all_train_rows = np.asarray(split["train_indices"], dtype=np.int64)
    outer_validation_rows = np.asarray(split["val_indices"], dtype=np.int64)
    if max_train_samples > 0:
        if max_train_samples < 4 or max_train_samples > len(all_train_rows):
            raise ValueError("max_train_samples must be 0 or between 4 and train size")
        train_rows = np.sort(
            np.random.default_rng(seed).choice(
                all_train_rows, size=max_train_samples, replace=False
            )
        )
    else:
        train_rows = all_train_rows
    rng = np.random.default_rng(seed)
    order = rng.permutation(train_rows)
    inner_count = max(1, int(round(len(train_rows) * inner_validation_fraction)))
    if inner_count >= len(train_rows):
        raise ValueError("inner validation split leaves no fitting samples")
    inner_validation_rows = np.sort(order[:inner_count])
    inner_fit_rows = np.sort(order[inner_count:])
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    phase, scale, anchor = _v10_phase_scale(
        work_dir,
        positions,
        all_train_rows,
        train_rows,
        bs_position,
        exclude_same_index=True,
    )
    phase_by_index = np.ones(len(positions), dtype=np.complex64)
    scale_by_index = np.ones(len(positions), dtype=np.float32)
    anchor_by_index = np.zeros(len(positions), dtype=np.int64)
    phase_by_index[train_rows] = phase
    scale_by_index[train_rows] = scale
    anchor_by_index[train_rows] = anchor
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_power = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )
    pas = _base_pas_features(
        train_rows,
        base_targets,
        base_power,
        phase_by_index,
        scale_by_index,
    )
    pointcloud = np.load(
        work_dir / POINTCLOUD_FEATURE_FILENAME, allow_pickle=False
    )["features"]
    identity_perm = np.arange(len(train_rows), dtype=np.int64)
    shuffled_perm = np.random.default_rng(permutation_seed).permutation(
        len(train_rows)
    )
    full_features: dict[str, np.ndarray] = {}
    for method, permutation in (
        ("basic-mask", identity_perm),
        ("pointcloud-mask", None),
        ("pointcloud-mask-shuffled", shuffled_perm),
    ):
        feature = _feature_matrix(
            positions,
            train_rows,
            anchor_by_index[train_rows],
            bs_position,
            pointcloud,
            pas,
            point_permutation=permutation,
        )
        if method == "basic-mask":
            raw_dim = raw_position_features(positions[:1], bs_position).shape[1]
            point_start = raw_dim + 3
            feature[:, point_start : point_start + len(POINTCLOUD_COLUMNS)] = 0.0
        expanded = np.zeros((len(positions), feature.shape[1]), dtype=np.float32)
        expanded[train_rows] = feature
        full_features[method] = expanded
    arrays = (
        targets,
        true_power,
        base_targets,
        base_power,
        phase_by_index,
        scale_by_index,
    )
    started = time.time()
    states: dict[str, Any] = {}
    models: dict[str, Any] = {}
    normalizers: dict[str, dict[str, np.ndarray]] = {}
    for method in METHODS:
        state, result, mean, std = _fit_method(
            method,
            full_features[method],
            train_rows,
            inner_fit_rows,
            inner_validation_rows,
            arrays,
            delay_indices,
            seed=seed,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
            device=device,
            nmse_guard_weight=nmse_guard_weight,
            identity_weight=identity_weight,
            nmse_tolerance=nmse_tolerance,
            q90_ratio_ceiling=q90_ratio_ceiling,
        )
        states[method] = state
        models[method] = result
        normalizers[method] = {"mean": mean, "std": std}
        history_path = work_dir / f"bounded_pas_predictor_v12_{method}_history.csv"
        with history_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=result["history"][0].keys())
            writer.writeheader()
            writer.writerows(result["history"])
    checkpoint = {
        "schema_version": 1,
        "methods": states,
        "normalizers": normalizers,
        "config": {
            "input_dim": int(next(iter(full_features.values())).shape[1]),
            "hidden_dim": hidden_dim,
            "hidden_layers": hidden_layers,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "seed": seed,
            "permutation_seed": permutation_seed,
            "validation_permutation_seed": permutation_seed + 1,
        },
        "outer_validation_indices": outer_validation_rows,
        "train_indices": all_train_rows,
        "fit_indices": train_rows,
    }
    torch.save(checkpoint, work_dir / CHECKPOINT_FILENAME)
    result = {
        "completed_at": utc_now(),
        "fit_scope": "all targets, early stopping, bounds, and normalizers use outer-training positions only",
        "outer_validation_target_usage": "none during fit or selection",
        "base_model": "confidence-scale-v10-pointcloud-ridge-scale",
        "train_samples_available": int(len(all_train_rows)),
        "train_samples_used": int(len(train_rows)),
        "inner_fit_samples": int(len(inner_fit_rows)),
        "inner_validation_samples": int(len(inner_validation_rows)),
        "mask_bounds": [lower_bound, upper_bound],
        "shared_mask_shape": [M_V, M_H],
        "shared_across": ["two polarizations", "four UE antennas", "192 subcarriers"],
        "models": models,
        "device": device,
        "elapsed_seconds": time.time() - started,
        "checkpoint": str(work_dir / CHECKPOINT_FILENAME),
        "evidence_level": "exploratory_post_hoc_single_outer_split",
        "known_limitation": "frozen v2 leave-one-out bases may use inner-validation positions as neighbours",
    }
    save_json(work_dir / CALIBRATION_FILENAME, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _apply_spatial_mask(prediction: np.ndarray, mask: np.ndarray) -> np.ndarray:
    grid = channel_to_grid_np(prediction)
    angle = np.fft.fft2(grid, axes=(-4, -3), norm="ortho")
    corrected_angle = angle * mask.reshape(-1, 1, M_V, M_H, 1, 1)
    corrected_grid = np.fft.ifft2(
        corrected_angle, axes=(-4, -3), norm="ortho"
    )
    return grid_to_channel_np(corrected_grid).astype(np.complex64)


def evaluate_bounded_pas_predictor(
    work_dir: Path, *, batch_size: int, limit: int, device: str
) -> dict[str, dict[str, Any]]:
    import torch

    work_dir = work_dir.resolve()
    device = resolve_device(device)
    manifest, split, positions, _, _, delay_indices = _training_arrays(work_dir)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    full_validation = np.asarray(split["val_indices"], dtype=np.int64)
    validation = full_validation[:limit] if limit > 0 else full_validation
    if limit == 0:
        outputs = [
            work_dir / f"metrics_bounded-pas-predictor-v12-{method}.json"
            for method in ("v10-reference", *METHODS)
        ]
        existing = [str(path) for path in outputs if path.exists()]
        if existing:
            raise FileExistsError(
                f"bounded PAS metric artifacts already exist: {existing}"
            )
    checkpoint = torch.load(
        work_dir / CHECKPOINT_FILENAME,
        map_location="cpu",
        weights_only=False,
    )
    if not np.array_equal(full_validation, checkpoint["outer_validation_indices"]):
        raise RuntimeError("bounded PAS checkpoint does not match validation split")
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    phase, scale, anchor = _v10_phase_scale(
        work_dir,
        positions,
        train_indices,
        validation,
        bs_position,
        exclude_same_index=False,
    )
    phase_by_index = np.ones(len(positions), dtype=np.complex64)
    scale_by_index = np.ones(len(positions), dtype=np.float32)
    phase_by_index[validation] = phase
    scale_by_index[validation] = scale
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_power = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )
    pas = _base_pas_features(
        validation,
        base_targets,
        base_power,
        phase_by_index,
        scale_by_index,
    )
    pointcloud = np.load(
        work_dir / POINTCLOUD_FEATURE_FILENAME, allow_pickle=False
    )["features"]
    shuffled = np.random.default_rng(
        int(checkpoint["config"]["validation_permutation_seed"])
    ).permutation(len(validation))
    feature_by_method: dict[str, np.ndarray] = {}
    for method, permutation in (
        ("basic-mask", np.arange(len(validation))),
        ("pointcloud-mask", None),
        ("pointcloud-mask-shuffled", shuffled),
    ):
        feature = _feature_matrix(
            positions,
            validation,
            anchor,
            bs_position,
            pointcloud,
            pas,
            point_permutation=permutation,
        )
        if method == "basic-mask":
            raw_dim = raw_position_features(positions[:1], bs_position).shape[1]
            point_start = raw_dim + 3
            feature[:, point_start : point_start + len(POINTCLOUD_COLUMNS)] = 0.0
        norm = checkpoint["normalizers"][method]
        feature_by_method[method] = _normalized(
            feature, np.asarray(norm["mean"]), np.asarray(norm["std"])
        )
    models = {}
    for method in METHODS:
        model = BoundedPASMaskMLP.build(
            int(checkpoint["config"]["input_dim"]),
            hidden_dim=int(checkpoint["config"]["hidden_dim"]),
            hidden_layers=int(checkpoint["config"]["hidden_layers"]),
            lower_bound=float(checkpoint["config"]["lower_bound"]),
            upper_bound=float(checkpoint["config"]["upper_bound"]),
        )
        model.load_state_dict(checkpoint["methods"][method])
        model.to(device).eval()
        models[method] = model
    metrics = {"v10-reference": StreamingCompetitionMetrics()}
    metrics.update({method: StreamingCompetitionMetrics() for method in METHODS})
    masks: dict[str, list[np.ndarray]] = {method: [] for method in METHODS}
    source = _required_source_paths(Path(manifest["project_root"]))
    channels = np.load(source["train_channel"], mmap_mode="r", allow_pickle=False)
    original_indices = np.asarray(split["original_indices"], dtype=np.int64)
    started = time.time()
    with torch.no_grad():
        for start in range(0, len(validation), batch_size):
            stop = min(start + batch_size, len(validation))
            rows = validation[start:stop]
            prediction = normalized_target_to_channel_np(
                np.asarray(base_targets[rows], dtype=np.float32),
                np.asarray(base_power[rows], dtype=np.float32),
                delay_indices,
            )
            prediction = (
                prediction
                * phase[start:stop, None, None, None]
                * scale[start:stop, None, None, None]
            ).astype(np.complex64)
            target = np.stack(
                [
                    np.asarray(channels[int(original_indices[int(row)])])
                    for row in rows
                ]
            )
            metrics["v10-reference"].update(target, prediction)
            for method in METHODS:
                x = torch.from_numpy(feature_by_method[method][start:stop]).to(
                    device
                )
                mask = models[method](x).cpu().numpy()
                corrected = _apply_spatial_mask(prediction, mask)
                metrics[method].update(target, corrected)
                masks[method].append(mask)
            print(
                f"evaluate bounded PAS predictor {stop}/{len(validation)} "
                f"elapsed={time.time() - started:.1f}s",
                flush=True,
            )
    results: dict[str, dict[str, Any]] = {}
    for method, accumulator in metrics.items():
        result = accumulator.compute()
        if method == "v10-reference":
            mask_values = np.ones((len(validation), M_V * M_H), dtype=np.float32)
        else:
            mask_values = np.concatenate(masks[method], axis=0)
        result.update(
            {
                "method": f"bounded-pas-predictor-v12-{method}",
                "completed_at": utc_now(),
                "validation_indices_count": int(len(validation)),
                "candidate_scope": "training split only",
                "outer_validation_target_usage": "evaluation only; never used for fitting or selection",
                "mask_mean": float(np.mean(mask_values)),
                "mask_min": float(np.min(mask_values)),
                "mask_max": float(np.max(mask_values)),
                "evidence_level": "exploratory_post_hoc_single_outer_split",
                "elapsed_seconds": time.time() - started,
            }
        )
        if limit == 0:
            output = work_dir / f"metrics_{result['method']}.json"
            if output.exists():
                raise FileExistsError(f"refusing to overwrite {output}")
            save_json(output, result)
        results[method] = result
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def report_bounded_pas_predictor(work_dir: Path) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    metrics = {}
    for method in ("v10-reference", *METHODS):
        path = work_dir / f"metrics_bounded-pas-predictor-v12-{method}.json"
        if not path.exists():
            raise FileNotFoundError(path)
        metrics[method] = json.loads(path.read_text(encoding="utf-8"))
    reference = metrics["v10-reference"]
    proposed = metrics["pointcloud-mask"]
    controls = [metrics["basic-mask"], metrics["pointcloud-mask-shuffled"]]
    checks = {
        "composite_gain_at_least_0p001": proposed["composite_score"]
        >= reference["composite_score"] + 0.001,
        "pointcloud_exceeds_controls_by_0p0003": all(
            proposed["composite_score"] >= control["composite_score"] + 0.0003
            for control in controls
        ),
        "global_nmse_no_more_than_0p02_worse": proposed["C3_global_NMSE"]
        <= reference["C3_global_NMSE"] + 0.02,
        "q90_nmse_no_more_than_5_percent_worse": proposed["position_NMSE_q90"]
        <= reference["position_NMSE_q90"] * 1.05,
    }
    summary = {
        "completed_at": utc_now(),
        "decision": "retain" if all(checks.values()) else "reject_or_revise",
        "predeclared_checks": checks,
        "metrics": metrics,
        "evidence_level": "exploratory_post_hoc_single_outer_split",
    }
    if (work_dir / SUMMARY_FILENAME).exists():
        raise FileExistsError(f"refusing to overwrite {work_dir / SUMMARY_FILENAME}")
    save_json(work_dir / SUMMARY_FILENAME, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
