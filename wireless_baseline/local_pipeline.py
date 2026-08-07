from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from .local_neural import (
    LocalNeighbourAttention,
    cropped_target_to_channel_torch,
    differentiable_competition_score,
    fit_pair_normalizer,
    local_pair_features,
    nearest_training_neighbours,
    normalize_pair_features,
    phase_align_to_first,
)
from .metrics import StreamingCompetitionMetrics
from .pipeline import (
    _required_source_paths,
    load_json,
    resolve_device,
    save_json,
    utc_now,
)
from .transforms import (
    complex_to_real_vector,
    normalized_target_to_channel_np,
    real_vector_to_complex_crop,
)


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _training_arrays(work_dir: Path) -> tuple[dict[str, Any], Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    manifest = load_json(work_dir / "manifest.json")
    split = np.load(work_dir / "split.npz")
    positions = np.load(work_dir / "positions.npy", allow_pickle=False)
    targets = np.load(work_dir / "targets.npy", mmap_mode="r", allow_pickle=False)
    log_rms = np.load(work_dir / "log10_rms.npy", mmap_mode="r", allow_pickle=False)
    return manifest, split, positions, targets, log_rms, np.asarray(manifest["delay_indices"], dtype=np.int64)


def _make_graph_features(
    positions: np.ndarray,
    query_indices: np.ndarray,
    candidate_indices: np.ndarray,
    k: int,
    bs_position: np.ndarray,
    *,
    exclude_same_index: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    neighbours, distances = nearest_training_neighbours(
        positions,
        query_indices,
        candidate_indices,
        k,
        exclude_same_index=exclude_same_index,
    )
    features = local_pair_features(
        positions, positions[query_indices], neighbours, bs_position
    )
    return neighbours, distances, features


def train_local_neural(
    work_dir: Path,
    *,
    k: int,
    device_requested: str,
    seed: int,
    hidden_dim: int,
    cell_dim: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    residual_weight: float,
    patience: int,
    print_every: int,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    work_dir = work_dir.resolve()
    model_id = f"local_neural_k{k}_s{seed}"
    model_dir = work_dir / "models" / model_id
    checkpoint_path = model_dir / "best.pt"
    if checkpoint_path.exists():
        raise FileExistsError(f"{checkpoint_path} already exists; refusing to overwrite")
    model_dir.mkdir(parents=True, exist_ok=True)

    manifest, split, positions, targets, log_rms, delay_indices = _training_arrays(work_dir)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    val_indices = np.asarray(split["val_indices"], dtype=np.int64)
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
    train_features = normalize_pair_features(train_features_raw, feature_mean, feature_std)
    val_features = normalize_pair_features(val_features_raw, feature_mean, feature_std)
    del train_features_raw, val_features_raw

    device = resolve_device(device_requested)
    _seed_everything(seed)
    model = LocalNeighbourAttention(
        pair_feature_dim=train_features.shape[-1],
        num_delays=len(delay_indices),
        hidden_dim=hidden_dim,
        cell_dim=cell_dim,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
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

    def loader(size: int, training: bool) -> DataLoader:
        generator = torch.Generator().manual_seed(seed)
        return DataLoader(
            TensorDataset(torch.arange(size, dtype=torch.long)),
            batch_size=min(batch_size, size),
            shuffle=training,
            num_workers=0,
            generator=generator if training else None,
        )

    train_loader = loader(len(train_indices), True)
    val_loader = loader(len(val_indices), False)

    def run_epoch(training: bool) -> dict[str, float]:
        model.train(training)
        query_indices = train_indices if training else val_indices
        neighbours = train_neighbours if training else val_neighbours
        distances = train_distances if training else val_distances
        features = train_features if training else val_features
        active_loader = train_loader if training else val_loader
        totals = {name: 0.0 for name in ("loss", "score", "pas", "pdp", "nmse", "mix")}
        count = 0
        for (row_tensor,) in active_loader:
            rows = row_tensor.numpy()
            query = query_indices[rows]
            neighbour = neighbours[rows]
            true_target = torch.from_numpy(np.array(targets[query], copy=True)).to(device)
            neighbour_target = torch.from_numpy(np.array(targets[neighbour], copy=True)).to(device)
            true_power = torch.from_numpy(np.array(log_rms[query], copy=True)).to(device)
            neighbour_power = torch.from_numpy(np.array(log_rms[neighbour], copy=True)).to(device)
            feature_t = torch.from_numpy(np.array(features[rows], copy=True)).to(device)
            distance_t = torch.from_numpy(np.array(distances[rows], copy=True)).to(device)
            with torch.set_grad_enabled(training):
                prediction_target, prediction_power, diagnostics = model(
                    neighbour_target, feature_t, distance_t, neighbour_power
                )
                true_channel = cropped_target_to_channel_torch(
                    true_target, true_power, delay_t
                )
                prediction_channel = cropped_target_to_channel_torch(
                    prediction_target, prediction_power, delay_t
                )
                score, components = differentiable_competition_score(
                    true_channel, prediction_channel
                )
                base = neighbour_target[:, 0]
                residual = torch.mean((prediction_target - base) ** 2) / torch.clamp(
                    torch.mean(base**2), min=1e-8
                )
                loss = 1.0 - score + residual_weight * residual
                if training:
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite local-neural loss before backward")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    if not all(
                        parameter.grad is None or torch.isfinite(parameter.grad).all()
                        for parameter in model.parameters()
                    ):
                        raise RuntimeError("non-finite local-neural gradient")
                    optimizer.step()
            n = len(rows)
            totals["loss"] += float(loss.detach()) * n
            totals["score"] += float(score.detach()) * n
            totals["pas"] += float(components["pas"].detach()) * n
            totals["pdp"] += float(components["pdp"].detach()) * n
            totals["nmse"] += float(components["nmse"].detach()) * n
            totals["mix"] += float(diagnostics["mix_fraction"].detach()) * n
            count += n
        return {name: value / count for name, value in totals.items()}

    history: list[dict[str, float | int]] = []
    best_score = -float("inf")
    best_epoch = 0
    stale = 0
    started = time.time()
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
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_kind": "local_neighbour_attention",
                    "pair_feature_dim": train_features.shape[-1],
                    "num_delays": len(delay_indices),
                    "hidden_dim": hidden_dim,
                    "cell_dim": cell_dim,
                    "k": k,
                    "feature_mean": feature_mean,
                    "feature_std": feature_std,
                    "bs_position": bs_position,
                    "delay_indices": delay_indices,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_validation_crop_score": best_score,
                    "residual_weight": residual_weight,
                },
                checkpoint_path,
            )
        else:
            stale += 1
        if epoch == 1 or epoch % print_every == 0:
            print(
                f"epoch={epoch} train_score={train_stats['score']:.6f} "
                f"val_score={val_stats['score']:.6f} val_nmse={val_stats['nmse']:.6f} "
                f"mix={val_stats['mix']:.4f} lr={lr:.2e}",
                flush=True,
            )
        if stale >= patience:
            print(f"early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
            break

    history_path = model_dir / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    selected = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(selected["model_state"])
    reloaded = run_epoch(False)
    if not math.isfinite(reloaded["score"]):
        raise RuntimeError("reloaded checkpoint produced a non-finite validation score")
    if abs(reloaded["score"] - best_score) > 1e-5:
        raise RuntimeError("reloaded checkpoint validation score does not match selection score")

    result = {
        "completed_at": utc_now(),
        "model_kind": "local_neighbour_attention",
        "model_id": model_id,
        "device": device,
        "seed": seed,
        "k": k,
        "parameter_count": parameter_count,
        "hidden_dim": hidden_dim,
        "cell_dim": cell_dim,
        "max_epochs": epochs,
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": 1.0 - best_score,
        "best_validation_crop_score": best_score,
        "reloaded_val_loss": 1.0 - reloaded["score"],
        "reloaded_validation_crop_score": reloaded["score"],
        "training_seconds": time.time() - started,
        "checkpoint": str(checkpoint_path),
        "history": str(history_path),
        "selection_scope": "held-out validation; crop reconstruction proxy only",
    }
    save_json(model_dir / "train_result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _load_local_model(checkpoint_path: Path, device: str) -> tuple[LocalNeighbourAttention, dict[str, Any]]:
    import torch

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("model_kind") != "local_neighbour_attention":
        raise ValueError("checkpoint is not a local-neighbour model")
    model = LocalNeighbourAttention(
        pair_feature_dim=int(checkpoint["pair_feature_dim"]),
        num_delays=int(checkpoint["num_delays"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        cell_dim=int(checkpoint["cell_dim"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def evaluate_local_method(
    work_dir: Path,
    *,
    method: str,
    checkpoint: Path | None,
    device_requested: str,
    batch_size: int,
    limit: int,
) -> dict[str, Any]:
    import torch

    if method not in {"local-idw", "local-model"}:
        raise ValueError(f"unknown local method {method}")
    if method == "local-model" and checkpoint is None:
        raise ValueError("local-model evaluation requires --checkpoint")
    work_dir = work_dir.resolve()
    manifest, split, positions, targets, log_rms, delay_indices = _training_arrays(work_dir)
    root = Path(manifest["project_root"])
    source = _required_source_paths(root)
    channels = np.load(source["train_channel"], mmap_mode="r", allow_pickle=False)
    original_indices = np.asarray(split["original_indices"], dtype=np.int64)
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    val_indices = np.asarray(split["val_indices"], dtype=np.int64)
    if limit > 0:
        val_indices = val_indices[:limit]

    if method == "local-model":
        device = resolve_device(device_requested)
        model, selected = _load_local_model(checkpoint.resolve(), device)
        k = int(selected["k"])
        if not np.array_equal(np.asarray(selected["delay_indices"]), delay_indices):
            raise ValueError("checkpoint delay indices differ from work directory")
    else:
        device = "cpu"
        selected = None
        k = 8
    neighbours, distances, feature_raw = _make_graph_features(
        positions,
        val_indices,
        train_indices,
        k,
        np.asarray(manifest["bs_position"], dtype=np.float32),
        exclude_same_index=False,
    )
    if selected is not None:
        features = normalize_pair_features(
            feature_raw,
            np.asarray(selected["feature_mean"]),
            np.asarray(selected["feature_std"]),
        )
    else:
        features = feature_raw
    del feature_raw

    metrics = StreamingCompetitionMetrics()
    started = time.time()
    for start in range(0, len(val_indices), batch_size):
        stop = min(len(val_indices), start + batch_size)
        neighbour = neighbours[start:stop]
        neighbour_target_np = np.array(targets[neighbour], copy=True)
        neighbour_power_np = np.array(log_rms[neighbour], copy=True)
        if method == "local-model":
            with torch.no_grad():
                prediction_target_t, prediction_power_t, _ = model(
                    torch.from_numpy(neighbour_target_np).to(device),
                    torch.from_numpy(np.array(features[start:stop], copy=True)).to(device),
                    torch.from_numpy(np.array(distances[start:stop], copy=True)).to(device),
                    torch.from_numpy(neighbour_power_np).to(device),
                )
            prediction_target = prediction_target_t.cpu().numpy().astype(np.float32)
            prediction_power = prediction_power_t.cpu().numpy().astype(np.float32)
        else:
            crop = real_vector_to_complex_crop(neighbour_target_np, len(delay_indices))
            crop_t = torch.from_numpy(crop)
            aligned = phase_align_to_first(crop_t).numpy()
            weights = 1.0 / np.maximum(distances[start:stop], 1e-3) ** 2
            weights /= weights.sum(axis=1, keepdims=True)
            mixed = np.sum(weights[..., None, None, None, None, None] * aligned, axis=1)
            prediction_target = complex_to_real_vector(mixed)
            prediction_power = np.sum(weights * neighbour_power_np, axis=1).astype(np.float32)

        prediction_channel = normalized_target_to_channel_np(
            prediction_target, prediction_power, delay_indices
        )
        for offset, prediction in enumerate(prediction_channel):
            local_idx = int(val_indices[start + offset])
            true_channel = np.asarray(channels[int(original_indices[local_idx])])
            metrics.update(true_channel, prediction)
        print(
            f"evaluate {method} {stop}/{len(val_indices)} elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    result = metrics.compute()
    result.update(
        {
            "method": method,
            "completed_at": utc_now(),
            "validation_indices_count": int(len(val_indices)),
            "candidate_scope": "training split only",
            "k": k,
            "checkpoint": str(checkpoint.resolve()) if checkpoint else None,
            "elapsed_seconds": time.time() - started,
            "evidence_level": "exploratory_single_split",
        }
    )
    suffix = checkpoint.parent.name if checkpoint else f"k{k}"
    output = work_dir / f"metrics_{method}_{suffix}.json"
    if output.exists():
        raise FileExistsError(f"{output} already exists; refusing to overwrite")
    save_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
