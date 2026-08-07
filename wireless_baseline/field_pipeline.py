from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from .field_neural import LowRankChannelResidualField
from .local_neural import (
    cropped_target_to_channel_torch,
    differentiable_competition_score,
    fit_pair_normalizer,
    normalize_pair_features,
)
from .local_pipeline import _make_graph_features, _training_arrays
from .map_pipeline import _permuted_map_features
from .metrics import StreamingCompetitionMetrics
from .pipeline import _required_source_paths, resolve_device, save_json, utc_now
from .residual_pipeline import _load_residual_model
from .transforms import (
    fit_feature_normalizer,
    normalize_features,
    normalized_target_to_channel_np,
    raw_position_features,
)


MODEL_KIND = "low_rank_channel_residual_field_v4"
BASIS_FILENAME = "residual_basis.npz"
BASE_TARGET_FILENAME = "v2_base_targets.npy"
BASE_POWER_FILENAME = "v2_base_log10_rms.npy"
TRAIN_RESIDUAL_FILENAME = "v2_train_residuals.npy"
TRAIN_LATENT_FILENAME = "v2_train_residual_latents.npy"


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _load_basis(work_dir: Path) -> dict[str, np.ndarray]:
    data = np.load(work_dir / BASIS_FILENAME)
    return {name: data[name] for name in data.files}


def _verify_backbone_identity(
    selected: dict[str, Any],
    delay_indices: np.ndarray,
    bs_position: np.ndarray,
    k: int,
) -> None:
    if int(selected["k"]) != k:
        raise ValueError("requested k differs from the frozen v2 backbone")
    if not np.array_equal(np.asarray(selected["delay_indices"]), delay_indices):
        raise ValueError("delay indices differ from the frozen v2 backbone")
    if not np.allclose(np.asarray(selected["bs_position"]), bs_position):
        raise ValueError("BS position differs from the frozen v2 backbone")


def fit_residual_basis(
    work_dir: Path,
    *,
    backbone_checkpoint: Path,
    k: int,
    rank: int,
    device_requested: str,
    seed: int,
    niter: int,
    oversample: int,
    batch_size: int,
) -> dict[str, Any]:
    import torch

    work_dir = work_dir.resolve()
    backbone_checkpoint = backbone_checkpoint.resolve()
    output_paths = [
        work_dir / BASIS_FILENAME,
        work_dir / BASE_TARGET_FILENAME,
        work_dir / BASE_POWER_FILENAME,
        work_dir / TRAIN_RESIDUAL_FILENAME,
        work_dir / TRAIN_LATENT_FILENAME,
    ]
    if any(path.exists() for path in output_paths):
        existing = [str(path) for path in output_paths if path.exists()]
        raise FileExistsError(f"residual-basis artifacts already exist: {existing}")

    manifest, split, positions, targets, log_rms, delay_indices = _training_arrays(
        work_dir
    )
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    if np.intersect1d(train_indices, val_indices).size:
        raise RuntimeError("training and validation position indices overlap")
    if not 1 <= rank < min(len(train_indices), targets.shape[1]):
        raise ValueError("residual PCA rank is outside the valid range")
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    device = resolve_device(device_requested)
    model, selected = _load_residual_model(backbone_checkpoint, device)
    _verify_backbone_identity(selected, delay_indices, bs_position, k)

    train_neighbours, train_distances, train_feature_raw = _make_graph_features(
        positions,
        train_indices,
        train_indices,
        k,
        bs_position,
        exclude_same_index=True,
    )
    val_neighbours, val_distances, val_feature_raw = _make_graph_features(
        positions,
        val_indices,
        train_indices,
        k,
        bs_position,
        exclude_same_index=False,
    )
    recomputed_mean, recomputed_std = fit_pair_normalizer(train_feature_raw)
    if not np.allclose(
        recomputed_mean, np.asarray(selected["feature_mean"]), atol=1e-6
    ) or not np.allclose(
        recomputed_std, np.asarray(selected["feature_std"]), atol=1e-6
    ):
        raise ValueError("pair-feature normalizer differs from frozen v2 backbone")
    train_features = normalize_pair_features(
        train_feature_raw,
        np.asarray(selected["feature_mean"]),
        np.asarray(selected["feature_std"]),
    )
    val_features = normalize_pair_features(
        val_feature_raw,
        np.asarray(selected["feature_mean"]),
        np.asarray(selected["feature_std"]),
    )
    del train_feature_raw, val_feature_raw

    base_targets = np.lib.format.open_memmap(
        work_dir / BASE_TARGET_FILENAME,
        mode="w+",
        dtype=np.float32,
        shape=targets.shape,
    )
    base_power = np.lib.format.open_memmap(
        work_dir / BASE_POWER_FILENAME,
        mode="w+",
        dtype=np.float32,
        shape=(len(targets),),
    )

    def predict_split(
        query_indices: np.ndarray,
        neighbours: np.ndarray,
        distances: np.ndarray,
        features: np.ndarray,
        split_name: str,
    ) -> None:
        started = time.time()
        for start in range(0, len(query_indices), batch_size):
            stop = min(len(query_indices), start + batch_size)
            neighbour = neighbours[start:stop]
            with torch.no_grad():
                prediction_target_t, prediction_power_t, _ = model(
                    torch.from_numpy(np.array(targets[neighbour], copy=True)).to(
                        device
                    ),
                    torch.from_numpy(np.array(features[start:stop], copy=True)).to(
                        device
                    ),
                    torch.from_numpy(np.array(distances[start:stop], copy=True)).to(
                        device
                    ),
                    torch.from_numpy(np.array(log_rms[neighbour], copy=True)).to(
                        device
                    ),
                )
            query = query_indices[start:stop]
            base_targets[query] = prediction_target_t.cpu().numpy().astype(np.float32)
            base_power[query] = prediction_power_t.cpu().numpy().astype(np.float32)
            if stop % max(batch_size * 20, batch_size) == 0 or stop == len(query_indices):
                print(
                    f"v2 {split_name} predictions {stop}/{len(query_indices)} "
                    f"elapsed={time.time() - started:.1f}s",
                    flush=True,
                )

    predict_split(
        train_indices,
        train_neighbours,
        train_distances,
        train_features,
        "leave-one-out train",
    )
    predict_split(
        val_indices,
        val_neighbours,
        val_distances,
        val_features,
        "validation",
    )
    base_targets.flush()
    base_power.flush()

    residuals = np.lib.format.open_memmap(
        work_dir / TRAIN_RESIDUAL_FILENAME,
        mode="w+",
        dtype=np.float32,
        shape=(len(train_indices), targets.shape[1]),
    )
    residual_row_rms = np.empty(len(train_indices), dtype=np.float64)
    power_differences = np.empty(len(train_indices), dtype=np.float32)
    for start in range(0, len(train_indices), batch_size):
        stop = min(len(train_indices), start + batch_size)
        query = train_indices[start:stop]
        power_difference = np.asarray(log_rms[query]) - np.asarray(base_power[query])
        relative_scale = np.power(
            np.float32(10.0), power_difference, dtype=np.float32
        )
        residual = (
            np.asarray(targets[query], dtype=np.float32)
            * relative_scale[:, None]
            - np.asarray(base_targets[query], dtype=np.float32)
        )
        if not np.isfinite(residual).all():
            raise RuntimeError("non-finite leave-one-out v2 training residual")
        residuals[start:stop] = residual
        residual_row_rms[start:stop] = np.sqrt(
            np.mean(residual.astype(np.float64) ** 2, axis=1)
        )
        power_differences[start:stop] = power_difference
    residuals.flush()

    _seed_everything(seed)
    print(
        f"loading residual PCA matrix train={len(train_indices)} "
        f"dim={targets.shape[1]} rank={rank} device={device}",
        flush=True,
    )
    x = torch.from_numpy(np.asarray(residuals, dtype=np.float32)).to(device)
    mean = x.mean(dim=0)
    centered = x - mean
    q = min(rank + oversample, min(centered.shape))
    pca_started = time.time()
    _, singular_values, v = torch.pca_lowrank(
        centered, q=q, center=False, niter=niter
    )
    components = v[:, :rank].T.contiguous()
    singular_values = singular_values[:rank]
    total_energy = torch.sum(centered * centered).item()
    explained_ratio = float(
        torch.sum(singular_values * singular_values).item()
        / max(total_energy, 1e-30)
    )
    print(f"residual PCA fit elapsed={time.time() - pca_started:.1f}s", flush=True)

    mean_np = mean.detach().cpu().numpy().astype(np.float32)
    components_np = components.detach().cpu().numpy().astype(np.float32)
    singular_np = singular_values.detach().cpu().numpy().astype(np.float32)
    del centered, x, mean, components, singular_values, v
    if device == "cuda":
        torch.cuda.empty_cache()

    latents = np.lib.format.open_memmap(
        work_dir / TRAIN_LATENT_FILENAME,
        mode="w+",
        dtype=np.float32,
        shape=(len(train_indices), rank),
    )
    mean_t = torch.from_numpy(mean_np).to(device)
    components_t = torch.from_numpy(components_np).to(device)
    for start in range(0, len(train_indices), batch_size):
        stop = min(len(train_indices), start + batch_size)
        batch = torch.from_numpy(np.array(residuals[start:stop], copy=True)).to(
            device
        )
        latent = (batch - mean_t) @ components_t.T
        latents[start:stop] = latent.detach().cpu().numpy().astype(np.float32)
    latents.flush()
    latent_array = np.asarray(latents, dtype=np.float32)
    latent_mean = latent_array.mean(axis=0, dtype=np.float64).astype(np.float32)
    latent_std = latent_array.std(axis=0, dtype=np.float64).astype(np.float32)
    latent_std[latent_std < 1e-7] = 1.0

    np.savez(
        work_dir / BASIS_FILENAME,
        mean=mean_np,
        components=components_np,
        singular_values=singular_np,
        latent_mean=latent_mean,
        latent_std=latent_std,
    )
    del base_targets, base_power, residuals, latents

    result = {
        "completed_at": utc_now(),
        "rank": rank,
        "oversample": oversample,
        "niter": niter,
        "device": device,
        "seed": seed,
        "explained_training_residual_energy_ratio": explained_ratio,
        "basis_fit_scope": "leave-one-out training positions only",
        "training_residual_definition": "true target rescaled to frozen-v2 log RMS minus frozen-v2 target",
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(val_indices)),
        "target_dimension": int(targets.shape[1]),
        "backbone_checkpoint": str(backbone_checkpoint),
        "backbone_sha256": _sha256(backbone_checkpoint),
        "backbone_selected_epoch": int(selected["best_epoch"]),
        "backbone_selected_score": float(selected["best_validation_full_score"]),
        "residual_row_rms": {
            "mean": float(np.mean(residual_row_rms)),
            "median": float(np.median(residual_row_rms)),
            "q90": float(np.quantile(residual_row_rms, 0.9)),
            "q99": float(np.quantile(residual_row_rms, 0.99)),
            "max": float(np.max(residual_row_rms)),
        },
        "true_minus_v2_log10_rms": {
            "min": float(np.min(power_differences)),
            "median": float(np.median(power_differences)),
            "max": float(np.max(power_differences)),
        },
        "basis_file": str(work_dir / BASIS_FILENAME),
        "base_targets_file": str(work_dir / BASE_TARGET_FILENAME),
        "base_power_file": str(work_dir / BASE_POWER_FILENAME),
        "training_residuals_file": str(work_dir / TRAIN_RESIDUAL_FILENAME),
        "training_latents_file": str(work_dir / TRAIN_LATENT_FILENAME),
    }
    save_json(work_dir / "residual_basis_fit.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _raw_context_features(
    distances: np.ndarray,
    neighbours: np.ndarray,
    log_rms: np.ndarray,
    base_log_rms: np.ndarray,
    query_indices: np.ndarray,
) -> np.ndarray:
    neighbour_power = np.asarray(log_rms[neighbours], dtype=np.float32)
    query_base_power = np.asarray(base_log_rms[query_indices], dtype=np.float32)
    relative_distance = distances / np.maximum(distances[:, :1], 1e-3)
    return np.concatenate(
        [
            np.log1p(np.asarray(distances, dtype=np.float32)),
            np.log(np.maximum(relative_distance, 1.0)).astype(np.float32),
            neighbour_power - query_base_power[:, None],
            query_base_power[:, None],
        ],
        axis=1,
    ).astype(np.float32)


def _field_feature_arrays(
    positions: np.ndarray,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    train_neighbours: np.ndarray,
    val_neighbours: np.ndarray,
    train_distances: np.ndarray,
    val_distances: np.ndarray,
    log_rms: np.ndarray,
    base_power: np.ndarray,
    bs_position: np.ndarray,
    *,
    shuffle_map_features: bool,
    map_permutation_seed: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    train_map_raw = raw_position_features(positions[train_indices], bs_position)
    val_map_raw = raw_position_features(positions[val_indices], bs_position)
    map_mean, map_std = fit_feature_normalizer(train_map_raw)
    train_map = normalize_features(train_map_raw, map_mean, map_std)
    val_map = normalize_features(val_map_raw, map_mean, map_std)
    train_map = _permuted_map_features(
        train_map,
        enabled=shuffle_map_features,
        seed=map_permutation_seed,
        split_name="train",
    )
    val_map = _permuted_map_features(
        val_map,
        enabled=shuffle_map_features,
        seed=map_permutation_seed,
        split_name="validation",
    )

    train_context_raw = _raw_context_features(
        train_distances,
        train_neighbours,
        log_rms,
        base_power,
        train_indices,
    )
    val_context_raw = _raw_context_features(
        val_distances,
        val_neighbours,
        log_rms,
        base_power,
        val_indices,
    )
    context_mean, context_std = fit_feature_normalizer(train_context_raw)
    train_context = normalize_pair_features(
        train_context_raw, context_mean, context_std
    )
    val_context = normalize_pair_features(val_context_raw, context_mean, context_std)
    return (
        train_map,
        val_map,
        train_context,
        val_context,
        map_mean,
        map_std,
        context_mean,
        context_std,
    )


def train_residual_field(
    work_dir: Path,
    *,
    backbone_checkpoint: Path,
    k: int,
    device_requested: str,
    seed: int,
    hidden_dim: int,
    map_hidden_dim: int,
    map_frequencies: tuple[float, ...],
    max_residual_scale: float,
    shuffle_map_features: bool,
    map_permutation_seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    latent_loss_weight: float,
    nmse_guard_weight: float,
    residual_regularization: float,
    patience: int,
    print_every: int,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    work_dir = work_dir.resolve()
    backbone_checkpoint = backbone_checkpoint.resolve()
    suffix = "_shuffled" if shuffle_map_features else ""
    basis = _load_basis(work_dir)
    rank = int(basis["components"].shape[0])
    model_id = f"residual_field_r{rank}_k{k}_s{seed}{suffix}"
    model_dir = work_dir / "models" / model_id
    checkpoint_path = model_dir / "best.pt"
    if checkpoint_path.exists():
        raise FileExistsError(f"{checkpoint_path} already exists; refusing to overwrite")
    model_dir.mkdir(parents=True, exist_ok=True)

    manifest, split, positions, targets, log_rms, delay_indices = _training_arrays(
        work_dir
    )
    source = _required_source_paths(Path(manifest["project_root"]))
    full_channels = np.load(
        source["train_channel"], mmap_mode="r", allow_pickle=False
    )
    original_indices = np.asarray(split["original_indices"], dtype=np.int64)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    if np.intersect1d(train_indices, val_indices).size:
        raise RuntimeError("training and validation position indices overlap")
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_power = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )
    train_latents = np.load(
        work_dir / TRAIN_LATENT_FILENAME, mmap_mode="r", allow_pickle=False
    )
    basis_fit = json.loads((work_dir / "residual_basis_fit.json").read_text("utf-8"))
    if _sha256(backbone_checkpoint) != basis_fit["backbone_sha256"]:
        raise ValueError("training backbone differs from residual-basis backbone")
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    train_neighbours, train_distances, _ = _make_graph_features(
        positions,
        train_indices,
        train_indices,
        k,
        bs_position,
        exclude_same_index=True,
    )
    val_neighbours, val_distances, _ = _make_graph_features(
        positions,
        val_indices,
        train_indices,
        k,
        bs_position,
        exclude_same_index=False,
    )
    (
        train_map,
        val_map,
        train_context,
        val_context,
        map_mean,
        map_std,
        context_mean,
        context_std,
    ) = _field_feature_arrays(
        positions,
        train_indices,
        val_indices,
        train_neighbours,
        val_neighbours,
        train_distances,
        val_distances,
        log_rms,
        base_power,
        bs_position,
        shuffle_map_features=shuffle_map_features,
        map_permutation_seed=map_permutation_seed,
    )
    latent_targets_standard = (
        np.asarray(train_latents, dtype=np.float32) - basis["latent_mean"]
    ) / basis["latent_std"]

    device = resolve_device(device_requested)
    _seed_everything(seed)
    model = LowRankChannelResidualField(
        map_feature_dim=train_map.shape[-1],
        context_feature_dim=train_context.shape[-1],
        residual_mean=basis["mean"],
        components=basis["components"],
        latent_mean=basis["latent_mean"],
        latent_std=basis["latent_std"],
        hidden_dim=hidden_dim,
        map_hidden_dim=map_hidden_dim,
        map_frequencies=map_frequencies,
        max_residual_scale=max_residual_scale,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(5, patience // 4),
        min_lr=1e-6,
    )
    delay_t = torch.from_numpy(delay_indices).to(device=device, dtype=torch.long)

    resolved_config = {
        "model_kind": MODEL_KIND,
        "model_id": model_id,
        "work_dir": str(work_dir),
        "device": device,
        "seed": seed,
        "k": k,
        "rank": rank,
        "basis_fit_scope": basis_fit["basis_fit_scope"],
        "basis_explained_training_residual_energy_ratio": basis_fit[
            "explained_training_residual_energy_ratio"
        ],
        "backbone_checkpoint": str(backbone_checkpoint),
        "backbone_sha256": basis_fit["backbone_sha256"],
        "hidden_dim": hidden_dim,
        "map_hidden_dim": map_hidden_dim,
        "map_frequencies": list(map_frequencies),
        "max_residual_scale": max_residual_scale,
        "shuffle_map_features": shuffle_map_features,
        "map_permutation_seed": map_permutation_seed,
        "max_epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "latent_loss_weight": latent_loss_weight,
        "nmse_guard_weight": nmse_guard_weight,
        "residual_regularization": residual_regularization,
        "patience": patience,
        "selection_metric": "validation original-full-channel composite score",
        "power_estimator": "cached frozen-v2 IDW log10 RMS",
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(val_indices)),
    }
    save_json(model_dir / "resolved_config.json", resolved_config)

    def make_loader(size: int, training: bool) -> DataLoader:
        generator = torch.Generator().manual_seed(seed)
        return DataLoader(
            TensorDataset(torch.arange(size, dtype=torch.long)),
            batch_size=min(batch_size, size),
            shuffle=training,
            num_workers=0,
            generator=generator if training else None,
        )

    train_loader = make_loader(len(train_indices), True)
    val_loader = make_loader(len(val_indices), False)

    def run_epoch(training: bool) -> dict[str, float]:
        model.train(training)
        query_indices = train_indices if training else val_indices
        map_features = train_map if training else val_map
        context_features = train_context if training else val_context
        active_loader = train_loader if training else val_loader
        names = (
            "loss",
            "score",
            "pas",
            "pdp",
            "nmse",
            "latent_loss",
            "residual_scale",
            "decoded_residual_rms",
            "applied_residual_rms",
            "standardized_coefficient_rms",
        )
        totals = {name: 0.0 for name in names}
        error_energy_total = 0.0
        target_energy_total = 0.0
        count = 0
        for (row_tensor,) in active_loader:
            rows = row_tensor.numpy()
            query = query_indices[rows]
            base_target_t = torch.from_numpy(
                np.array(base_targets[query], copy=True)
            ).to(device)
            base_power_t = torch.from_numpy(
                np.array(base_power[query], copy=True)
            ).to(device)
            map_t = torch.from_numpy(np.array(map_features[rows], copy=True)).to(
                device
            )
            context_t = torch.from_numpy(
                np.array(context_features[rows], copy=True)
            ).to(device)
            with torch.set_grad_enabled(training):
                (
                    prediction_target,
                    prediction_power,
                    predicted_latent_standard,
                    diagnostics,
                ) = model(base_target_t, base_power_t, map_t, context_t)
                if training:
                    true_target = torch.from_numpy(
                        np.array(targets[query], copy=True)
                    ).to(device)
                    true_power = torch.from_numpy(
                        np.array(log_rms[query], copy=True)
                    ).to(device)
                    true_channel = cropped_target_to_channel_torch(
                        true_target, true_power, delay_t
                    )
                    latent_target_t = torch.from_numpy(
                        np.array(latent_targets_standard[rows], copy=True)
                    ).to(device)
                    latent_loss = torch.mean(
                        (predicted_latent_standard - latent_target_t) ** 2
                    )
                else:
                    true_channel = torch.from_numpy(
                        np.array(full_channels[original_indices[query]], copy=True)
                    ).to(device)
                    latent_loss = prediction_target.new_tensor(0.0)
                prediction_channel = cropped_target_to_channel_torch(
                    prediction_target, prediction_power, delay_t
                )
                score, components = differentiable_competition_score(
                    true_channel, prediction_channel
                )
                loss = (
                    1.0
                    - score
                    + nmse_guard_weight * torch.log1p(components["nmse"])
                    + latent_loss_weight * latent_loss
                    + residual_regularization * diagnostics["residual_scale"] ** 2
                )
                if training:
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite residual-field loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    if not all(
                        parameter.grad is None or torch.isfinite(parameter.grad).all()
                        for parameter in model.parameters()
                    ):
                        raise RuntimeError("non-finite residual-field gradient")
                    optimizer.step()
            n = len(rows)
            totals["loss"] += float(loss.detach()) * n
            totals["score"] += float(score.detach()) * n
            totals["pas"] += float(components["pas"].detach()) * n
            totals["pdp"] += float(components["pdp"].detach()) * n
            totals["nmse"] += float(components["nmse"].detach()) * n
            totals["latent_loss"] += float(latent_loss.detach()) * n
            for name in (
                "residual_scale",
                "decoded_residual_rms",
                "applied_residual_rms",
                "standardized_coefficient_rms",
            ):
                totals[name] += float(diagnostics[name].detach()) * n
            error_energy_total += float(components["error_energy"].detach())
            target_energy_total += float(components["target_energy"].detach())
            count += n
        result = {name: value / count for name, value in totals.items()}
        result["nmse"] = error_energy_total / max(target_energy_total, 1e-30)
        result["score"] = (
            0.4 * result["pas"]
            + 0.4 * result["pdp"]
            + 0.2 / (1.0 + result["nmse"])
        )
        return result

    def save_checkpoint(epoch: int, score: float) -> None:
        torch.save(
            {
                "model_state": model.state_dict(),
                "model_kind": MODEL_KIND,
                "map_feature_dim": train_map.shape[-1],
                "context_feature_dim": train_context.shape[-1],
                "rank": rank,
                "target_dimension": targets.shape[1],
                "hidden_dim": hidden_dim,
                "map_hidden_dim": map_hidden_dim,
                "map_frequencies": list(map_frequencies),
                "max_residual_scale": max_residual_scale,
                "shuffle_map_features": shuffle_map_features,
                "map_permutation_seed": map_permutation_seed,
                "map_mean": map_mean,
                "map_std": map_std,
                "context_mean": context_mean,
                "context_std": context_std,
                "k": k,
                "bs_position": bs_position,
                "delay_indices": delay_indices,
                "seed": seed,
                "best_epoch": epoch,
                "best_validation_full_score": score,
                "backbone_checkpoint": str(backbone_checkpoint),
                "backbone_sha256": basis_fit["backbone_sha256"],
                "backbone_selected_score": float(
                    basis_fit["backbone_selected_score"]
                ),
                "basis_explained_training_residual_energy_ratio": basis_fit[
                    "explained_training_residual_energy_ratio"
                ],
                "power_estimator": "cached_frozen_v2_log10_rms",
            },
            checkpoint_path,
        )

    started = time.time()
    initial_val = run_epoch(False)
    if abs(initial_val["residual_scale"]) > 1e-12:
        raise RuntimeError("initial residual field is not exactly at frozen v2")
    backbone_score = float(basis_fit["backbone_selected_score"])
    if abs(initial_val["score"] - backbone_score) > 1e-5:
        raise RuntimeError(
            "residual-field epoch-0 score differs from frozen v2: "
            f"{initial_val['score']} versus {backbone_score}"
        )
    best_score = initial_val["score"]
    best_epoch = 0
    save_checkpoint(best_epoch, best_score)
    print(
        f"epoch=0 v2_anchor val_score={best_score:.6f} "
        f"val_pas={initial_val['pas']:.6f} val_pdp={initial_val['pdp']:.6f} "
        f"val_nmse={initial_val['nmse']:.6f}",
        flush=True,
    )

    history: list[dict[str, float | int]] = []
    stale = 0
    for epoch in range(1, epochs + 1):
        train_stats = run_epoch(True)
        val_stats = run_epoch(False)
        scheduler.step(val_stats["score"])
        lr = float(optimizer.param_groups[0]["lr"])
        row: dict[str, float | int] = {"epoch": epoch, "learning_rate": lr}
        row.update({f"train_{key}": value for key, value in train_stats.items()})
        row.update({f"val_{key}": value for key, value in val_stats.items()})
        history.append(row)
        if val_stats["score"] > best_score + 1e-7:
            best_score = val_stats["score"]
            best_epoch = epoch
            stale = 0
            save_checkpoint(best_epoch, best_score)
        else:
            stale += 1
        if epoch == 1 or epoch % print_every == 0:
            print(
                f"epoch={epoch} train_score={train_stats['score']:.6f} "
                f"train_latent_loss={train_stats['latent_loss']:.4f} "
                f"val_score={val_stats['score']:.6f} "
                f"val_nmse={val_stats['nmse']:.6f} "
                f"scale={val_stats['residual_scale']:.4f} lr={lr:.2e}",
                flush=True,
            )
        if stale >= patience:
            print(f"early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
            break

    history_path = model_dir / "history.csv"
    if history:
        with history_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

    selected = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(selected["model_state"])
    reloaded = run_epoch(False)
    if not math.isfinite(reloaded["score"]):
        raise RuntimeError("reloaded residual-field checkpoint is non-finite")
    if abs(reloaded["score"] - best_score) > 1e-5:
        raise RuntimeError("reloaded validation score differs from selected score")

    result = {
        "completed_at": utc_now(),
        "model_kind": MODEL_KIND,
        "model_id": model_id,
        "device": device,
        "seed": seed,
        "k": k,
        "rank": rank,
        "parameter_count": parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "basis_explained_training_residual_energy_ratio": basis_fit[
            "explained_training_residual_energy_ratio"
        ],
        "backbone_checkpoint": str(backbone_checkpoint),
        "backbone_sha256": basis_fit["backbone_sha256"],
        "hidden_dim": hidden_dim,
        "map_hidden_dim": map_hidden_dim,
        "map_frequencies": list(map_frequencies),
        "max_residual_scale": max_residual_scale,
        "shuffle_map_features": shuffle_map_features,
        "map_permutation_seed": map_permutation_seed,
        "max_epochs": epochs,
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "initial_v2_validation_full_score": initial_val["score"],
        "best_validation_full_score": best_score,
        "best_val_loss": 1.0 - best_score,
        "reloaded_validation_full_score": reloaded["score"],
        "reloaded_val_loss": 1.0 - reloaded["score"],
        "training_seconds": time.time() - started,
        "checkpoint": str(checkpoint_path),
        "history": str(history_path),
        "selection_scope": "held-out original full channels; epoch 0 is exact cached v2",
    }
    save_json(model_dir / "train_result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _load_field_model(
    checkpoint_path: Path, device: str
) -> tuple[LowRankChannelResidualField, dict[str, Any]]:
    import torch

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("model_kind") != MODEL_KIND:
        raise ValueError("checkpoint is not a low-rank residual-field v4 model")
    state = checkpoint["model_state"]
    model = LowRankChannelResidualField(
        map_feature_dim=int(checkpoint["map_feature_dim"]),
        context_feature_dim=int(checkpoint["context_feature_dim"]),
        residual_mean=state["residual_mean"],
        components=state["components"],
        latent_mean=state["latent_mean"],
        latent_std=state["latent_std"],
        hidden_dim=int(checkpoint["hidden_dim"]),
        map_hidden_dim=int(checkpoint["map_hidden_dim"]),
        map_frequencies=tuple(float(value) for value in checkpoint["map_frequencies"]),
        max_residual_scale=float(checkpoint["max_residual_scale"]),
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, checkpoint


def _evaluation_feature_arrays(
    selected: dict[str, Any],
    positions: np.ndarray,
    train_indices: np.ndarray,
    all_val_indices: np.ndarray,
    log_rms: np.ndarray,
    base_power: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bs_position = np.asarray(selected["bs_position"], dtype=np.float32)
    neighbours, distances, _ = _make_graph_features(
        positions,
        all_val_indices,
        train_indices,
        int(selected["k"]),
        bs_position,
        exclude_same_index=False,
    )
    map_raw = raw_position_features(positions[all_val_indices], bs_position)
    map_features = normalize_features(
        map_raw,
        np.asarray(selected["map_mean"]),
        np.asarray(selected["map_std"]),
    )
    map_features = _permuted_map_features(
        map_features,
        enabled=bool(selected["shuffle_map_features"]),
        seed=int(selected["map_permutation_seed"]),
        split_name="validation",
    )
    context_raw = _raw_context_features(
        distances,
        neighbours,
        log_rms,
        base_power,
        all_val_indices,
    )
    context_features = normalize_pair_features(
        context_raw,
        np.asarray(selected["context_mean"]),
        np.asarray(selected["context_std"]),
    )
    return neighbours, distances, map_features, context_features


def evaluate_residual_field(
    work_dir: Path,
    *,
    checkpoint: Path,
    device_requested: str,
    batch_size: int,
    limit: int,
) -> dict[str, Any]:
    import torch

    work_dir = work_dir.resolve()
    checkpoint = checkpoint.resolve()
    manifest, split, positions, targets, log_rms, delay_indices = _training_arrays(
        work_dir
    )
    source = _required_source_paths(Path(manifest["project_root"]))
    channels = np.load(source["train_channel"], mmap_mode="r", allow_pickle=False)
    original_indices = np.asarray(split["original_indices"], dtype=np.int64)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    all_val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    base_targets = np.load(
        work_dir / BASE_TARGET_FILENAME, mmap_mode="r", allow_pickle=False
    )
    base_power = np.load(
        work_dir / BASE_POWER_FILENAME, mmap_mode="r", allow_pickle=False
    )

    device = resolve_device(device_requested)
    model, selected = _load_field_model(checkpoint, device)
    if not np.array_equal(np.asarray(selected["delay_indices"]), delay_indices):
        raise ValueError("checkpoint delay indices differ from work directory")
    _, _, all_val_map, all_val_context = _evaluation_feature_arrays(
        selected,
        positions,
        train_indices,
        all_val_indices,
        log_rms,
        base_power,
    )
    val_indices = all_val_indices
    val_map = all_val_map
    val_context = all_val_context
    if limit > 0:
        val_indices = val_indices[:limit]
        val_map = val_map[:limit]
        val_context = val_context[:limit]

    metrics = StreamingCompetitionMetrics()
    names = (
        "residual_scale",
        "decoded_residual_rms",
        "applied_residual_rms",
        "standardized_coefficient_rms",
    )
    diagnostic_totals = {name: 0.0 for name in names}
    diagnostic_count = 0
    started = time.time()
    for start in range(0, len(val_indices), batch_size):
        stop = min(len(val_indices), start + batch_size)
        query = val_indices[start:stop]
        with torch.no_grad():
            prediction_target_t, prediction_power_t, _, diagnostics = model(
                torch.from_numpy(np.array(base_targets[query], copy=True)).to(device),
                torch.from_numpy(np.array(base_power[query], copy=True)).to(device),
                torch.from_numpy(np.array(val_map[start:stop], copy=True)).to(device),
                torch.from_numpy(np.array(val_context[start:stop], copy=True)).to(device),
            )
        prediction_channel = normalized_target_to_channel_np(
            prediction_target_t.cpu().numpy().astype(np.float32),
            prediction_power_t.cpu().numpy().astype(np.float32),
            delay_indices,
        )
        n = stop - start
        for name in names:
            diagnostic_totals[name] += float(diagnostics[name].cpu()) * n
        diagnostic_count += n
        for offset, prediction in enumerate(prediction_channel):
            local_idx = int(query[offset])
            true_channel = np.asarray(channels[int(original_indices[local_idx])])
            metrics.update(true_channel, prediction)
        print(
            f"evaluate residual-field {stop}/{len(val_indices)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    result = metrics.compute()
    method = (
        "residual-field-v4-shuffled"
        if bool(selected["shuffle_map_features"])
        else "residual-field-v4"
    )
    result.update(
        {
            "method": method,
            "completed_at": utc_now(),
            "validation_indices_count": int(len(val_indices)),
            "candidate_scope": "training split only",
            "basis_fit_scope": "leave-one-out training positions only",
            "map_normalization_scope": "training split only",
            "rank": int(selected["rank"]),
            "k": int(selected["k"]),
            "checkpoint": str(checkpoint),
            "selected_validation_epoch": int(selected["best_epoch"]),
            "selected_validation_score": float(
                selected["best_validation_full_score"]
            ),
            "backbone_checkpoint": selected["backbone_checkpoint"],
            "backbone_sha256": selected["backbone_sha256"],
            "backbone_selected_score": float(selected["backbone_selected_score"]),
            "shuffle_map_features": bool(selected["shuffle_map_features"]),
            "map_permutation_seed": int(selected["map_permutation_seed"]),
            "basis_explained_training_residual_energy_ratio": float(
                selected["basis_explained_training_residual_energy_ratio"]
            ),
            **{
                name: diagnostic_totals[name] / max(diagnostic_count, 1)
                for name in names
            },
            "power_estimator": "cached_frozen_v2_log10_rms",
            "elapsed_seconds": time.time() - started,
            "evidence_level": "exploratory_single_split",
        }
    )
    output = work_dir / f"metrics_{method}_{checkpoint.parent.name}.json"
    if output.exists():
        raise FileExistsError(f"{output} already exists; refusing to overwrite")
    save_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def evaluate_residual_basis_oracle(
    work_dir: Path,
    *,
    batch_size: int,
    limit: int,
) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    manifest, split, _, targets, log_rms, delay_indices = _training_arrays(work_dir)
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
    basis = _load_basis(work_dir)
    rank = int(basis["components"].shape[0])
    metrics = StreamingCompetitionMetrics()
    started = time.time()
    for start in range(0, len(val_indices), batch_size):
        stop = min(len(val_indices), start + batch_size)
        query = val_indices[start:stop]
        power_difference = np.asarray(log_rms[query]) - np.asarray(base_power[query])
        scale = np.power(np.float32(10.0), power_difference, dtype=np.float32)
        true_relative = np.asarray(targets[query], dtype=np.float32) * scale[:, None]
        residual = true_relative - np.asarray(base_targets[query], dtype=np.float32)
        latent = (residual - basis["mean"]) @ basis["components"].T
        reconstructed = basis["mean"] + latent @ basis["components"]
        prediction_target = np.asarray(base_targets[query]) + reconstructed
        prediction_channel = normalized_target_to_channel_np(
            prediction_target, np.asarray(base_power[query]), delay_indices
        )
        for offset, prediction in enumerate(prediction_channel):
            local_idx = int(query[offset])
            true_channel = np.asarray(channels[int(original_indices[local_idx])])
            metrics.update(true_channel, prediction)
        print(
            f"evaluate residual-field oracle {stop}/{len(val_indices)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    result = metrics.compute()
    result.update(
        {
            "method": "residual-field-pca-oracle",
            "completed_at": utc_now(),
            "validation_indices_count": int(len(val_indices)),
            "rank": rank,
            "basis_fit_scope": "leave-one-out training positions only",
            "validation_target_usage": "oracle projection only; never used for training or checkpoint selection",
            "elapsed_seconds": time.time() - started,
            "evidence_level": "diagnostic_oracle",
        }
    )
    output = work_dir / f"metrics_residual-field-pca-oracle_r{rank}.json"
    if output.exists():
        raise FileExistsError(f"{output} already exists; refusing to overwrite")
    save_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
