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

from .local_neural import (
    MapConditionedIDWResidualAttention,
    cropped_target_to_channel_torch,
    differentiable_competition_score,
    fit_pair_normalizer,
    normalize_pair_features,
)
from .local_pipeline import _make_graph_features, _training_arrays
from .metrics import StreamingCompetitionMetrics
from .pipeline import _required_source_paths, resolve_device, save_json, utc_now
from .transforms import (
    fit_feature_normalizer,
    normalize_features,
    normalized_target_to_channel_np,
    raw_position_features,
)


MODEL_KIND = "map_conditioned_idw_residual_v3"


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


def _permuted_map_features(
    features: np.ndarray,
    *,
    enabled: bool,
    seed: int,
    split_name: str,
) -> np.ndarray:
    """Destroy spatial correspondence without changing feature marginals."""
    features = np.asarray(features, dtype=np.float32)
    if not enabled:
        return features
    offsets = {"train": 0, "validation": 104729}
    if split_name not in offsets:
        raise ValueError(f"unknown split name {split_name}")
    rng = np.random.default_rng(seed + offsets[split_name])
    return np.array(features[rng.permutation(len(features))], copy=True)


def _map_arrays(
    positions: np.ndarray,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    bs_position: np.ndarray,
    *,
    shuffle_map_features: bool,
    map_permutation_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_raw = raw_position_features(positions[train_indices], bs_position)
    val_raw = raw_position_features(positions[val_indices], bs_position)
    map_mean, map_std = fit_feature_normalizer(train_raw)
    train_map = normalize_features(train_raw, map_mean, map_std)
    val_map = normalize_features(val_raw, map_mean, map_std)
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
    return train_map, val_map, map_mean, map_std


def train_map_conditioned_residual(
    work_dir: Path,
    *,
    backbone_checkpoint: Path,
    k: int,
    device_requested: str,
    seed: int,
    map_hidden_dim: int,
    map_rank: int,
    map_frequencies: tuple[float, ...],
    max_map_logit_residual: float,
    shuffle_map_features: bool,
    map_permutation_seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    nmse_guard_weight: float,
    map_regularization: float,
    patience: int,
    print_every: int,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    work_dir = work_dir.resolve()
    backbone_checkpoint = backbone_checkpoint.resolve()
    suffix = "_shuffled" if shuffle_map_features else ""
    model_id = f"map_residual_k{k}_s{seed}{suffix}"
    model_dir = work_dir / "models" / model_id
    checkpoint_path = model_dir / "best.pt"
    if checkpoint_path.exists():
        raise FileExistsError(f"{checkpoint_path} already exists; refusing to overwrite")
    if not backbone_checkpoint.exists():
        raise FileNotFoundError(backbone_checkpoint)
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
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)

    train_neighbours, train_distances, train_features_raw = _make_graph_features(
        positions,
        train_indices,
        train_indices,
        k,
        bs_position,
        exclude_same_index=True,
    )
    val_neighbours, val_distances, val_features_raw = _make_graph_features(
        positions,
        val_indices,
        train_indices,
        k,
        bs_position,
        exclude_same_index=False,
    )
    feature_mean, feature_std = fit_pair_normalizer(train_features_raw)
    train_features = normalize_pair_features(
        train_features_raw, feature_mean, feature_std
    )
    val_features = normalize_pair_features(
        val_features_raw, feature_mean, feature_std
    )
    del train_features_raw, val_features_raw
    train_map, val_map, map_mean, map_std = _map_arrays(
        positions,
        train_indices,
        val_indices,
        bs_position,
        shuffle_map_features=shuffle_map_features,
        map_permutation_seed=map_permutation_seed,
    )

    device = resolve_device(device_requested)
    backbone = torch.load(
        backbone_checkpoint, map_location=device, weights_only=False
    )
    if backbone.get("model_kind") != "idw_residual_attention_v2":
        raise ValueError("backbone checkpoint is not an IDW-residual v2 model")
    if int(backbone["k"]) != k:
        raise ValueError("map model k differs from v2 backbone k")
    if not np.array_equal(np.asarray(backbone["delay_indices"]), delay_indices):
        raise ValueError("map work directory delay indices differ from backbone")
    if not np.allclose(np.asarray(backbone["bs_position"]), bs_position):
        raise ValueError("map work directory BS position differs from backbone")
    if not np.allclose(np.asarray(backbone["feature_mean"]), feature_mean, atol=1e-6):
        raise ValueError("pair-feature normalizer differs from v2 backbone")
    if not np.allclose(np.asarray(backbone["feature_std"]), feature_std, atol=1e-6):
        raise ValueError("pair-feature normalizer differs from v2 backbone")

    _seed_everything(seed)
    model = MapConditionedIDWResidualAttention(
        pair_feature_dim=train_features.shape[-1],
        map_feature_dim=train_map.shape[-1],
        num_delays=len(delay_indices),
        hidden_dim=int(backbone["hidden_dim"]),
        cell_dim=int(backbone["cell_dim"]),
        max_logit_residual=float(backbone["max_logit_residual"]),
        map_hidden_dim=map_hidden_dim,
        map_rank=map_rank,
        map_frequencies=map_frequencies,
        max_map_logit_residual=max_map_logit_residual,
    ).to(device)
    model.load_v2_backbone(backbone["model_state"])
    model.freeze_v2_backbone()
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise RuntimeError("map model has no trainable parameters")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in trainable_parameters
    )
    optimizer = torch.optim.AdamW(
        trainable_parameters, lr=learning_rate, weight_decay=weight_decay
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
        "backbone_checkpoint": str(backbone_checkpoint),
        "backbone_sha256": _sha256(backbone_checkpoint),
        "backbone_selected_epoch": int(backbone["best_epoch"]),
        "backbone_selected_score": float(backbone["best_validation_full_score"]),
        "backbone_frozen": True,
        "map_feature_source": "train-normalized raw_position_features",
        "map_hidden_dim": map_hidden_dim,
        "map_rank": map_rank,
        "map_frequencies": list(map_frequencies),
        "max_map_logit_residual": max_map_logit_residual,
        "shuffle_map_features": shuffle_map_features,
        "map_permutation_seed": map_permutation_seed,
        "max_epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "nmse_guard_weight": nmse_guard_weight,
        "map_regularization": map_regularization,
        "patience": patience,
        "selection_metric": "validation original-full-channel composite score",
        "power_estimator": "fixed inverse-distance weighted neighbour log10 RMS",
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
        neighbours = train_neighbours if training else val_neighbours
        distances = train_distances if training else val_distances
        features = train_features if training else val_features
        map_features = train_map if training else val_map
        active_loader = train_loader if training else val_loader
        names = (
            "loss",
            "score",
            "pas",
            "pdp",
            "nmse",
            "residual_strength",
            "map_residual_strength",
            "weight_change",
            "map_weight_change",
            "map_context_rms",
        )
        totals = {name: 0.0 for name in names}
        error_energy_total = 0.0
        target_energy_total = 0.0
        count = 0
        for (row_tensor,) in active_loader:
            rows = row_tensor.numpy()
            query = query_indices[rows]
            neighbour = neighbours[rows]
            true_target = torch.from_numpy(np.array(targets[query], copy=True)).to(
                device
            )
            neighbour_target = torch.from_numpy(
                np.array(targets[neighbour], copy=True)
            ).to(device)
            true_power = torch.from_numpy(np.array(log_rms[query], copy=True)).to(
                device
            )
            neighbour_power = torch.from_numpy(
                np.array(log_rms[neighbour], copy=True)
            ).to(device)
            feature_t = torch.from_numpy(np.array(features[rows], copy=True)).to(
                device
            )
            distance_t = torch.from_numpy(np.array(distances[rows], copy=True)).to(
                device
            )
            map_t = torch.from_numpy(np.array(map_features[rows], copy=True)).to(
                device
            )
            with torch.set_grad_enabled(training):
                prediction_target, prediction_power, diagnostics = model(
                    neighbour_target,
                    feature_t,
                    distance_t,
                    neighbour_power,
                    map_t,
                )
                if training:
                    true_channel = cropped_target_to_channel_torch(
                        true_target, true_power, delay_t
                    )
                else:
                    true_channel = torch.from_numpy(
                        np.array(full_channels[original_indices[query]], copy=True)
                    ).to(device)
                prediction_channel = cropped_target_to_channel_torch(
                    prediction_target, prediction_power, delay_t
                )
                score, components = differentiable_competition_score(
                    true_channel, prediction_channel
                )
                nmse_guard = torch.log1p(components["nmse"])
                map_penalty = diagnostics["map_residual_strength"] ** 2
                loss = (
                    1.0
                    - score
                    + nmse_guard_weight * nmse_guard
                    + map_regularization * map_penalty
                )
                if training:
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite map-residual loss before backward")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_parameters, 5.0)
                    if not all(
                        parameter.grad is None or torch.isfinite(parameter.grad).all()
                        for parameter in trainable_parameters
                    ):
                        raise RuntimeError("non-finite map-residual gradient")
                    optimizer.step()
            n = len(rows)
            totals["loss"] += float(loss.detach()) * n
            totals["score"] += float(score.detach()) * n
            totals["pas"] += float(components["pas"].detach()) * n
            totals["pdp"] += float(components["pdp"].detach()) * n
            totals["nmse"] += float(components["nmse"].detach()) * n
            totals["residual_strength"] += float(
                diagnostics["residual_strength"].detach()
            ) * n
            totals["map_residual_strength"] += float(
                diagnostics["map_residual_strength"].detach()
            ) * n
            totals["weight_change"] += float(
                diagnostics["mean_weight_change"].detach()
            ) * n
            totals["map_weight_change"] += float(
                diagnostics["mean_map_weight_change"].detach()
            ) * n
            totals["map_context_rms"] += float(
                diagnostics["map_context_rms"].detach()
            ) * n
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
                "pair_feature_dim": train_features.shape[-1],
                "map_feature_dim": train_map.shape[-1],
                "num_delays": len(delay_indices),
                "hidden_dim": int(backbone["hidden_dim"]),
                "cell_dim": int(backbone["cell_dim"]),
                "max_logit_residual": float(backbone["max_logit_residual"]),
                "map_hidden_dim": map_hidden_dim,
                "map_rank": map_rank,
                "map_frequencies": list(map_frequencies),
                "max_map_logit_residual": max_map_logit_residual,
                "shuffle_map_features": shuffle_map_features,
                "map_permutation_seed": map_permutation_seed,
                "k": k,
                "feature_mean": feature_mean,
                "feature_std": feature_std,
                "map_mean": map_mean,
                "map_std": map_std,
                "bs_position": bs_position,
                "delay_indices": delay_indices,
                "seed": seed,
                "best_epoch": epoch,
                "best_validation_full_score": score,
                "backbone_checkpoint": str(backbone_checkpoint),
                "backbone_sha256": resolved_config["backbone_sha256"],
                "backbone_selected_score": float(
                    backbone["best_validation_full_score"]
                ),
                "power_estimator": "fixed_idw_log10_rms",
            },
            checkpoint_path,
        )

    started = time.time()
    initial_val = run_epoch(False)
    if abs(initial_val["map_residual_strength"]) > 1e-12:
        raise RuntimeError("initial map residual is not exactly at the v2 backbone")
    backbone_score = float(backbone["best_validation_full_score"])
    if abs(initial_val["score"] - backbone_score) > 1e-5:
        raise RuntimeError(
            "map epoch-0 score differs from selected v2 backbone: "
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
                f"val_score={val_stats['score']:.6f} "
                f"val_nmse={val_stats['nmse']:.6f} "
                f"map_residual={val_stats['map_residual_strength']:.4f} "
                f"map_weight_change={val_stats['map_weight_change']:.5f} "
                f"lr={lr:.2e}",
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
        raise RuntimeError("reloaded map-residual checkpoint is non-finite")
    if abs(reloaded["score"] - best_score) > 1e-5:
        raise RuntimeError("reloaded validation score differs from selected score")

    result = {
        "completed_at": utc_now(),
        "model_kind": MODEL_KIND,
        "model_id": model_id,
        "device": device,
        "seed": seed,
        "k": k,
        "parameter_count": parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "backbone_checkpoint": str(backbone_checkpoint),
        "backbone_sha256": resolved_config["backbone_sha256"],
        "backbone_frozen": True,
        "map_hidden_dim": map_hidden_dim,
        "map_rank": map_rank,
        "map_frequencies": list(map_frequencies),
        "max_map_logit_residual": max_map_logit_residual,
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
        "selection_scope": "held-out original full channels; epoch 0 is exact frozen v2",
    }
    save_json(model_dir / "train_result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _load_map_model(
    checkpoint_path: Path, device: str
) -> tuple[MapConditionedIDWResidualAttention, dict[str, Any]]:
    import torch

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("model_kind") != MODEL_KIND:
        raise ValueError("checkpoint is not a map-conditioned residual v3 model")
    model = MapConditionedIDWResidualAttention(
        pair_feature_dim=int(checkpoint["pair_feature_dim"]),
        map_feature_dim=int(checkpoint["map_feature_dim"]),
        num_delays=int(checkpoint["num_delays"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        cell_dim=int(checkpoint["cell_dim"]),
        max_logit_residual=float(checkpoint["max_logit_residual"]),
        map_hidden_dim=int(checkpoint["map_hidden_dim"]),
        map_rank=int(checkpoint["map_rank"]),
        map_frequencies=tuple(float(value) for value in checkpoint["map_frequencies"]),
        max_map_logit_residual=float(checkpoint["max_map_logit_residual"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def evaluate_map_conditioned_residual(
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
    root = Path(manifest["project_root"])
    source = _required_source_paths(root)
    channels = np.load(source["train_channel"], mmap_mode="r", allow_pickle=False)
    original_indices = np.asarray(split["original_indices"], dtype=np.int64)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    all_val_indices = np.asarray(split["val_indices"], dtype=np.int64)

    device = resolve_device(device_requested)
    model, selected = _load_map_model(checkpoint, device)
    k = int(selected["k"])
    if not np.array_equal(np.asarray(selected["delay_indices"]), delay_indices):
        raise ValueError("checkpoint delay indices differ from work directory")
    bs_position = np.asarray(manifest["bs_position"], dtype=np.float32)
    all_val_map_raw = raw_position_features(positions[all_val_indices], bs_position)
    all_val_map = normalize_features(
        all_val_map_raw,
        np.asarray(selected["map_mean"]),
        np.asarray(selected["map_std"]),
    )
    all_val_map = _permuted_map_features(
        all_val_map,
        enabled=bool(selected["shuffle_map_features"]),
        seed=int(selected["map_permutation_seed"]),
        split_name="validation",
    )
    val_indices = all_val_indices
    val_map = all_val_map
    if limit > 0:
        val_indices = val_indices[:limit]
        val_map = val_map[:limit]

    neighbours, distances, feature_raw = _make_graph_features(
        positions,
        val_indices,
        train_indices,
        k,
        bs_position,
        exclude_same_index=False,
    )
    features = normalize_pair_features(
        feature_raw,
        np.asarray(selected["feature_mean"]),
        np.asarray(selected["feature_std"]),
    )
    del feature_raw

    metrics = StreamingCompetitionMetrics()
    names = (
        "residual_strength",
        "map_residual_strength",
        "mean_weight_change",
        "mean_map_weight_change",
        "map_context_rms",
    )
    diagnostic_totals = {name: 0.0 for name in names}
    diagnostic_count = 0
    started = time.time()
    for start in range(0, len(val_indices), batch_size):
        stop = min(len(val_indices), start + batch_size)
        neighbour = neighbours[start:stop]
        with torch.no_grad():
            prediction_target_t, prediction_power_t, diagnostics = model(
                torch.from_numpy(np.array(targets[neighbour], copy=True)).to(device),
                torch.from_numpy(np.array(features[start:stop], copy=True)).to(device),
                torch.from_numpy(np.array(distances[start:stop], copy=True)).to(device),
                torch.from_numpy(np.array(log_rms[neighbour], copy=True)).to(device),
                torch.from_numpy(np.array(val_map[start:stop], copy=True)).to(device),
            )
        prediction_target = prediction_target_t.cpu().numpy().astype(np.float32)
        prediction_power = prediction_power_t.cpu().numpy().astype(np.float32)
        prediction_channel = normalized_target_to_channel_np(
            prediction_target, prediction_power, delay_indices
        )
        n = stop - start
        for name in names:
            diagnostic_totals[name] += float(diagnostics[name].cpu()) * n
        diagnostic_count += n
        for offset, prediction in enumerate(prediction_channel):
            local_idx = int(val_indices[start + offset])
            true_channel = np.asarray(channels[int(original_indices[local_idx])])
            metrics.update(true_channel, prediction)
        print(
            f"evaluate map-residual {stop}/{len(val_indices)} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    result = metrics.compute()
    method = (
        "map-residual-v3-shuffled"
        if bool(selected["shuffle_map_features"])
        else "map-residual-v3"
    )
    result.update(
        {
            "method": method,
            "completed_at": utc_now(),
            "validation_indices_count": int(len(val_indices)),
            "candidate_scope": "training split only",
            "map_normalization_scope": "training split only",
            "k": k,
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
            "residual_strength": diagnostic_totals["residual_strength"]
            / max(diagnostic_count, 1),
            "map_residual_strength": diagnostic_totals[
                "map_residual_strength"
            ]
            / max(diagnostic_count, 1),
            "mean_weight_change": diagnostic_totals["mean_weight_change"]
            / max(diagnostic_count, 1),
            "mean_map_weight_change": diagnostic_totals[
                "mean_map_weight_change"
            ]
            / max(diagnostic_count, 1),
            "map_context_rms": diagnostic_totals["map_context_rms"]
            / max(diagnostic_count, 1),
            "power_estimator": "fixed_idw_log10_rms",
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
