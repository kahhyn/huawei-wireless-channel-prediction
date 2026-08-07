from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .transforms import M_H, M_P, M_V, N_SC, N_UE, raw_position_features


def nearest_training_neighbours(
    positions: np.ndarray,
    query_indices: np.ndarray,
    candidate_indices: np.ndarray,
    k: int,
    *,
    exclude_same_index: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted local sample indices and XY distances for each query."""
    query_indices = np.asarray(query_indices, dtype=np.int64)
    candidate_indices = np.asarray(candidate_indices, dtype=np.int64)
    if k < 1 or k > len(candidate_indices) - int(exclude_same_index):
        raise ValueError("k is incompatible with the number of candidate samples")
    query_xy = np.asarray(positions[query_indices, :2], dtype=np.float64)
    candidate_xy = np.asarray(positions[candidate_indices, :2], dtype=np.float64)
    distance2 = np.sum(
        (query_xy[:, None, :] - candidate_xy[None, :, :]) ** 2,
        axis=2,
        dtype=np.float64,
    )
    if exclude_same_index:
        candidate_lookup = {int(value): column for column, value in enumerate(candidate_indices)}
        for row, value in enumerate(query_indices):
            column = candidate_lookup.get(int(value))
            if column is not None:
                distance2[row, column] = np.inf
    order = np.argsort(distance2, axis=1, kind="stable")[:, :k]
    neighbours = candidate_indices[order]
    distances = np.sqrt(np.take_along_axis(distance2, order, axis=1))
    if not np.isfinite(distances).all():
        raise RuntimeError("non-finite nearest-neighbour distance")
    return neighbours.astype(np.int64), distances.astype(np.float32)


def nearest_external_neighbours(
    train_positions: np.ndarray,
    query_positions: np.ndarray,
    candidate_indices: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest neighbours for positions that are not rows of ``train_positions``."""
    candidate_indices = np.asarray(candidate_indices, dtype=np.int64)
    if k < 1 or k > len(candidate_indices):
        raise ValueError("k is incompatible with the number of candidate samples")
    query_xy = np.asarray(query_positions[:, :2], dtype=np.float64)
    candidate_xy = np.asarray(train_positions[candidate_indices, :2], dtype=np.float64)
    distance2 = np.sum(
        (query_xy[:, None, :] - candidate_xy[None, :, :]) ** 2,
        axis=2,
        dtype=np.float64,
    )
    order = np.argsort(distance2, axis=1, kind="stable")[:, :k]
    return (
        candidate_indices[order].astype(np.int64),
        np.sqrt(np.take_along_axis(distance2, order, axis=1)).astype(np.float32),
    )


def local_pair_features(
    positions: np.ndarray,
    query_positions: np.ndarray,
    neighbour_indices: np.ndarray,
    bs_position: np.ndarray,
) -> np.ndarray:
    """Build deployment-available query/neighbour geometry features."""
    query = np.asarray(query_positions, dtype=np.float32)
    neighbour = np.asarray(positions[neighbour_indices], dtype=np.float32)
    delta = query[:, None, :] - neighbour
    horizontal = np.linalg.norm(delta[..., :2], axis=-1, keepdims=True)
    distance = np.linalg.norm(delta, axis=-1, keepdims=True)
    unit_xy = delta[..., :2] / np.maximum(horizontal, 1e-6)
    query_absolute = raw_position_features(query, np.asarray(bs_position))
    query_absolute = np.repeat(query_absolute[:, None, :], neighbour_indices.shape[1], axis=1)
    return np.concatenate(
        [
            delta,
            horizontal,
            distance,
            unit_xy,
            np.log1p(distance),
            query_absolute,
        ],
        axis=-1,
    ).astype(np.float32)


def fit_pair_normalizer(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = np.asarray(features, dtype=np.float32).reshape(-1, features.shape[-1])
    mean = flat.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = flat.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def normalize_pair_features(
    features: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    return ((features - mean) / std).astype(np.float32)


def _vector_to_crop_torch(target: torch.Tensor, num_delays: int) -> torch.Tensor:
    complex_size = M_P * M_V * M_H * N_UE * num_delays
    if target.shape[-1] != 2 * complex_size:
        raise ValueError(f"unexpected target dimension {target.shape[-1]}")
    real = target[..., :complex_size]
    imag = target[..., complex_size:]
    return torch.complex(real, imag).reshape(
        *target.shape[:-1], M_P, M_V, M_H, N_UE, num_delays
    )


def _crop_to_vector_torch(crop: torch.Tensor) -> torch.Tensor:
    flat = crop.flatten(start_dim=-5)
    return torch.cat([flat.real, flat.imag], dim=-1)


def phase_align_to_first(neighbour_crop: torch.Tensor) -> torch.Tensor:
    """Align each neighbour to neighbour 0 per angle/delay cell over UE ports."""
    base = neighbour_crop[:, :1]
    correlation = torch.sum(torch.conj(neighbour_crop) * base, dim=-2)
    unit = correlation / torch.clamp(torch.abs(correlation), min=1e-8)
    return neighbour_crop * unit.unsqueeze(-2)


class LocalNeighbourAttention(nn.Module):
    """A residual, phase-aligned local channel interpolator.

    The zero-information anchor is the nearest-neighbour channel. The learned
    treatment is cell-wise attention over K phase-aligned neighbours plus a
    bounded correction to nearest-neighbour log RMS power.
    """

    def __init__(
        self,
        pair_feature_dim: int,
        num_delays: int,
        hidden_dim: int = 48,
        cell_dim: int = 32,
        distance_prior: float = 4.0,
    ) -> None:
        super().__init__()
        self.pair_feature_dim = pair_feature_dim
        self.num_delays = num_delays
        self.hidden_dim = hidden_dim
        self.cell_dim = cell_dim
        self.distance_prior = distance_prior
        self.geometry = nn.Sequential(
            nn.Linear(pair_feature_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, cell_dim),
        )
        self.pol_embedding = nn.Embedding(M_P, cell_dim)
        self.vertical_embedding = nn.Embedding(M_V, cell_dim)
        self.horizontal_embedding = nn.Embedding(M_H, cell_dim)
        self.delay_embedding = nn.Embedding(num_delays, cell_dim)
        self.local_power_scale = nn.Parameter(torch.tensor(0.0))
        # sigmoid(-3) ~= 0.047: the initial model stays close to 1-NN.
        self.mix_logit = nn.Parameter(torch.tensor(-3.0))
        self.power_head = nn.Sequential(
            nn.Linear(cell_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.power_head[-1].weight)
        nn.init.zeros_(self.power_head[-1].bias)

    def _cell_embedding(self) -> torch.Tensor:
        p = self.pol_embedding.weight[:, None, None, None, :]
        v = self.vertical_embedding.weight[None, :, None, None, :]
        h = self.horizontal_embedding.weight[None, None, :, None, :]
        d = self.delay_embedding.weight[None, None, None, :, :]
        return (p + v + h + d).reshape(-1, self.cell_dim)

    def forward(
        self,
        neighbour_target: torch.Tensor,
        pair_features: torch.Tensor,
        distances: torch.Tensor,
        neighbour_log_rms: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if neighbour_target.ndim != 3:
            raise ValueError("neighbour_target must have shape (batch, K, dimension)")
        crop = _vector_to_crop_torch(neighbour_target, self.num_delays)
        aligned = phase_align_to_first(crop)
        # One power feature for each (polarization, vertical, horizontal, delay) cell.
        local_power = torch.mean(torch.abs(aligned) ** 2, dim=-2)
        log_local_power = torch.log(torch.clamp(local_power, min=1e-6)).flatten(start_dim=2)
        log_local_power = log_local_power - log_local_power.mean(dim=1, keepdim=True)

        geometry_input = torch.cat([pair_features, neighbour_log_rms.unsqueeze(-1)], dim=-1)
        geometry = self.geometry(geometry_input)
        cells = self._cell_embedding()
        logits = torch.einsum("bkr,mr->bkm", geometry, cells) / math.sqrt(self.cell_dim)
        logits = logits + self.local_power_scale * log_local_power
        relative_distance = distances / torch.clamp(distances[:, :1], min=1e-3)
        logits = logits - self.distance_prior * torch.log(torch.clamp(relative_distance, min=1.0))[:, :, None]
        weights = torch.softmax(logits, dim=1)

        batch, neighbours = neighbour_target.shape[:2]
        aligned_cells = aligned.permute(0, 1, 2, 3, 4, 6, 5).reshape(
            batch, neighbours, -1, N_UE
        )
        mixed_cells = torch.sum(weights.unsqueeze(-1) * aligned_cells, dim=1)
        mixed = mixed_cells.reshape(batch, M_P, M_V, M_H, self.num_delays, N_UE)
        mixed = mixed.permute(0, 1, 2, 3, 5, 4)
        base = crop[:, 0]
        mix_fraction = torch.sigmoid(self.mix_logit)
        prediction_crop = base + mix_fraction * (mixed - base)

        global_attention = torch.softmax(-2.0 * torch.log(torch.clamp(relative_distance, min=1.0)), dim=1)
        pooled_geometry = torch.sum(global_attention.unsqueeze(-1) * geometry, dim=1)
        # The data contain genuine all-zero/outage samples at log10 RMS=-12,
        # while ordinary channels are near -4 to -6. A narrow residual cannot
        # represent that regime, so allow a bounded ten-decade correction and
        # clamp to the physically observed safe range.
        power_correction = 10.0 * torch.tanh(self.power_head(pooled_geometry).squeeze(-1))
        predicted_log_rms = torch.clamp(
            neighbour_log_rms[:, 0] + power_correction, min=-12.0, max=-3.0
        )
        diagnostics = {
            "mix_fraction": mix_fraction,
            "attention_entropy": torch.mean(
                -torch.sum(weights * torch.log(torch.clamp(weights, min=1e-8)), dim=1)
            ),
            "power_correction_rms": torch.sqrt(torch.mean(power_correction**2) + 1e-12),
        }
        return _crop_to_vector_torch(prediction_crop), predicted_log_rms, diagnostics


def inverse_distance_weights_torch(distances: torch.Tensor) -> torch.Tensor:
    inverse_square = torch.reciprocal(torch.clamp(distances, min=1e-3) ** 2)
    return inverse_square / torch.sum(inverse_square, dim=1, keepdim=True)


class IDWResidualAttention(nn.Module):
    """Bounded neural residual around phase-aligned inverse-distance weighting.

    At initialization ``residual_raw == 0``, so the output is exactly the
    phase-aligned IDW control. The network can only apply a bounded, normalized
    residual to IDW logits. Log RMS power remains the fixed IDW estimate.
    """

    def __init__(
        self,
        pair_feature_dim: int,
        num_delays: int,
        hidden_dim: int = 48,
        cell_dim: int = 32,
        max_logit_residual: float = 0.75,
    ) -> None:
        super().__init__()
        self.pair_feature_dim = pair_feature_dim
        self.num_delays = num_delays
        self.hidden_dim = hidden_dim
        self.cell_dim = cell_dim
        self.max_logit_residual = max_logit_residual
        self.geometry = nn.Sequential(
            nn.Linear(pair_feature_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, cell_dim),
        )
        self.pol_embedding = nn.Embedding(M_P, cell_dim)
        self.vertical_embedding = nn.Embedding(M_V, cell_dim)
        self.horizontal_embedding = nn.Embedding(M_H, cell_dim)
        self.delay_embedding = nn.Embedding(num_delays, cell_dim)
        self.local_power_scale = nn.Parameter(torch.tensor(0.0))
        self.residual_raw = nn.Parameter(torch.tensor(0.0))

    def _cell_embedding(self) -> torch.Tensor:
        p = self.pol_embedding.weight[:, None, None, None, :]
        v = self.vertical_embedding.weight[None, :, None, None, :]
        h = self.horizontal_embedding.weight[None, None, :, None, :]
        d = self.delay_embedding.weight[None, None, None, :, :]
        return (p + v + h + d).reshape(-1, self.cell_dim)

    def forward(
        self,
        neighbour_target: torch.Tensor,
        pair_features: torch.Tensor,
        distances: torch.Tensor,
        neighbour_log_rms: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if neighbour_target.ndim != 3:
            raise ValueError("neighbour_target must have shape (batch, K, dimension)")
        crop = _vector_to_crop_torch(neighbour_target, self.num_delays)
        aligned = phase_align_to_first(crop)
        base_weights = inverse_distance_weights_torch(distances)
        predicted_log_rms = torch.sum(base_weights * neighbour_log_rms, dim=1)

        relative_power = (neighbour_log_rms - predicted_log_rms[:, None]) / 3.0
        geometry_input = torch.cat([pair_features, relative_power.unsqueeze(-1)], dim=-1)
        geometry = self.geometry(geometry_input)
        cells = self._cell_embedding()
        raw_logits = torch.einsum("bkr,mr->bkm", geometry, cells) / math.sqrt(
            self.cell_dim
        )
        local_power = torch.mean(torch.abs(aligned) ** 2, dim=-2)
        log_local_power = torch.log(torch.clamp(local_power, min=1e-6)).flatten(
            start_dim=2
        )
        log_local_power = log_local_power - log_local_power.mean(dim=1, keepdim=True)
        raw_logits = raw_logits + self.local_power_scale * log_local_power
        # A bounded residual makes the treatment reversible and prevents the
        # learned weights from abandoning the strong IDW anchor.
        delta_logits = torch.tanh(raw_logits)
        residual_strength = self.max_logit_residual * torch.tanh(self.residual_raw)
        logits = torch.log(torch.clamp(base_weights, min=1e-8))[:, :, None]
        logits = logits + residual_strength * delta_logits
        weights = torch.softmax(logits, dim=1)

        batch, neighbours = neighbour_target.shape[:2]
        aligned_cells = aligned.permute(0, 1, 2, 3, 4, 6, 5).reshape(
            batch, neighbours, -1, N_UE
        )
        mixed_cells = torch.sum(weights.unsqueeze(-1) * aligned_cells, dim=1)
        prediction_crop = mixed_cells.reshape(
            batch, M_P, M_V, M_H, self.num_delays, N_UE
        ).permute(0, 1, 2, 3, 5, 4)
        diagnostics = {
            "residual_strength": residual_strength,
            "mean_weight_change": torch.mean(
                torch.abs(weights - base_weights[:, :, None])
            ),
            "attention_entropy": torch.mean(
                -torch.sum(weights * torch.log(torch.clamp(weights, min=1e-8)), dim=1)
            ),
        }
        return _crop_to_vector_torch(prediction_crop), predicted_log_rms, diagnostics


class MapConditionedIDWResidualAttention(IDWResidualAttention):
    """Scene-map correction on top of a frozen IDW-residual backbone.

    The backbone supplies the already validated local correction.  A separate
    multiscale coordinate encoder interacts with neighbour geometry and
    angle-delay cell embeddings to produce a second bounded logit residual.
    ``map_residual_raw`` is initialized to zero, so loading a v2 backbone gives
    an exact v2 prediction before any map training.  The v2 backbone can itself
    fall back to exact phase-aligned IDW.
    """

    def __init__(
        self,
        pair_feature_dim: int,
        map_feature_dim: int,
        num_delays: int,
        hidden_dim: int = 48,
        cell_dim: int = 32,
        max_logit_residual: float = 0.75,
        map_hidden_dim: int = 32,
        map_rank: int = 16,
        map_frequencies: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0),
        max_map_logit_residual: float = 0.75,
    ) -> None:
        super().__init__(
            pair_feature_dim=pair_feature_dim,
            num_delays=num_delays,
            hidden_dim=hidden_dim,
            cell_dim=cell_dim,
            max_logit_residual=max_logit_residual,
        )
        if map_feature_dim < 1:
            raise ValueError("map_feature_dim must be positive")
        if map_rank < 1:
            raise ValueError("map_rank must be positive")
        if not map_frequencies:
            raise ValueError("at least one map frequency is required")
        self.map_feature_dim = map_feature_dim
        self.map_hidden_dim = map_hidden_dim
        self.map_rank = map_rank
        self.max_map_logit_residual = max_map_logit_residual
        self.register_buffer(
            "map_frequencies",
            torch.tensor(tuple(map_frequencies), dtype=torch.float32),
        )
        expanded_dim = map_feature_dim * (1 + 2 * len(map_frequencies))
        self.map_encoder = nn.Sequential(
            nn.Linear(expanded_dim, map_hidden_dim),
            nn.SiLU(),
            nn.Linear(map_hidden_dim, map_rank),
            nn.Tanh(),
        )
        self.map_neighbour = nn.Sequential(
            nn.Linear(cell_dim, map_rank),
            nn.Tanh(),
        )
        self.map_pol_embedding = nn.Embedding(M_P, map_rank)
        self.map_vertical_embedding = nn.Embedding(M_V, map_rank)
        self.map_horizontal_embedding = nn.Embedding(M_H, map_rank)
        self.map_delay_embedding = nn.Embedding(num_delays, map_rank)
        self.map_residual_raw = nn.Parameter(torch.tensor(0.0))

    def _expanded_map_features(self, map_features: torch.Tensor) -> torch.Tensor:
        if map_features.ndim != 2 or map_features.shape[1] != self.map_feature_dim:
            raise ValueError(
                f"map_features must have shape (batch, {self.map_feature_dim})"
            )
        phase = (
            math.pi
            * map_features.unsqueeze(-1)
            * self.map_frequencies.to(dtype=map_features.dtype)
        )
        return torch.cat(
            [map_features, torch.sin(phase).flatten(1), torch.cos(phase).flatten(1)],
            dim=1,
        )

    def _map_cell_embedding(self) -> torch.Tensor:
        p = self.map_pol_embedding.weight[:, None, None, None, :]
        v = self.map_vertical_embedding.weight[None, :, None, None, :]
        h = self.map_horizontal_embedding.weight[None, None, :, None, :]
        d = self.map_delay_embedding.weight[None, None, None, :, :]
        return (p + v + h + d).reshape(-1, self.map_rank)

    def load_v2_backbone(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load a v2 state while requiring all non-map tensors to match."""
        incompatible = self.load_state_dict(state_dict, strict=False)
        unexpected = list(incompatible.unexpected_keys)
        missing_non_map = [
            key for key in incompatible.missing_keys if not key.startswith("map_")
        ]
        if unexpected or missing_non_map:
            raise ValueError(
                "incompatible v2 backbone: "
                f"unexpected={unexpected}, missing_non_map={missing_non_map}"
            )

    def freeze_v2_backbone(self) -> None:
        """Freeze every inherited local parameter; optimize only ``map_*``."""
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith("map_"))

    def forward(
        self,
        neighbour_target: torch.Tensor,
        pair_features: torch.Tensor,
        distances: torch.Tensor,
        neighbour_log_rms: torch.Tensor,
        map_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if neighbour_target.ndim != 3:
            raise ValueError("neighbour_target must have shape (batch, K, dimension)")
        crop = _vector_to_crop_torch(neighbour_target, self.num_delays)
        aligned = phase_align_to_first(crop)
        base_weights = inverse_distance_weights_torch(distances)
        predicted_log_rms = torch.sum(base_weights * neighbour_log_rms, dim=1)

        relative_power = (neighbour_log_rms - predicted_log_rms[:, None]) / 3.0
        geometry_input = torch.cat(
            [pair_features, relative_power.unsqueeze(-1)], dim=-1
        )
        geometry = self.geometry(geometry_input)
        cells = self._cell_embedding()
        raw_local_logits = torch.einsum(
            "bkr,mr->bkm", geometry, cells
        ) / math.sqrt(self.cell_dim)
        local_power = torch.mean(torch.abs(aligned) ** 2, dim=-2)
        log_local_power = torch.log(torch.clamp(local_power, min=1e-6)).flatten(
            start_dim=2
        )
        log_local_power = log_local_power - log_local_power.mean(
            dim=1, keepdim=True
        )
        raw_local_logits = (
            raw_local_logits + self.local_power_scale * log_local_power
        )
        local_strength = self.max_logit_residual * torch.tanh(self.residual_raw)
        backbone_logits = torch.log(torch.clamp(base_weights, min=1e-8))[:, :, None]
        backbone_logits = backbone_logits + local_strength * torch.tanh(
            raw_local_logits
        )
        backbone_weights = torch.softmax(backbone_logits, dim=1)

        map_context = self.map_encoder(self._expanded_map_features(map_features))
        neighbour_context = self.map_neighbour(geometry)
        map_interaction = neighbour_context * map_context[:, None, :]
        raw_map_logits = torch.einsum(
            "bkr,mr->bkm", map_interaction, self._map_cell_embedding()
        ) / math.sqrt(self.map_rank)
        map_strength = self.max_map_logit_residual * torch.tanh(
            self.map_residual_raw
        )
        logits = backbone_logits + map_strength * torch.tanh(raw_map_logits)
        weights = torch.softmax(logits, dim=1)

        batch, neighbours = neighbour_target.shape[:2]
        aligned_cells = aligned.permute(0, 1, 2, 3, 4, 6, 5).reshape(
            batch, neighbours, -1, N_UE
        )
        mixed_cells = torch.sum(weights.unsqueeze(-1) * aligned_cells, dim=1)
        prediction_crop = mixed_cells.reshape(
            batch, M_P, M_V, M_H, self.num_delays, N_UE
        ).permute(0, 1, 2, 3, 5, 4)
        diagnostics = {
            "residual_strength": local_strength,
            "map_residual_strength": map_strength,
            "mean_weight_change": torch.mean(
                torch.abs(weights - base_weights[:, :, None])
            ),
            "mean_map_weight_change": torch.mean(
                torch.abs(weights - backbone_weights)
            ),
            "map_context_rms": torch.sqrt(torch.mean(map_context**2) + 1e-12),
            "attention_entropy": torch.mean(
                -torch.sum(
                    weights * torch.log(torch.clamp(weights, min=1e-8)), dim=1
                )
            ),
        }
        return _crop_to_vector_torch(prediction_crop), predicted_log_rms, diagnostics


def cropped_target_to_channel_torch(
    target: torch.Tensor,
    log_rms: torch.Tensor,
    delay_indices: torch.Tensor,
) -> torch.Tensor:
    crop = _vector_to_crop_torch(target, int(delay_indices.numel()))
    scale = torch.pow(target.new_tensor(10.0), log_rms).reshape(-1, 1, 1, 1, 1, 1)
    crop = crop * scale
    angle_delay = torch.zeros(
        (len(target), M_P, M_V, M_H, N_UE, N_SC),
        dtype=crop.dtype,
        device=crop.device,
    )
    angle_delay = angle_delay.index_copy(-1, delay_indices, crop)
    angle = torch.fft.fft(angle_delay, dim=-1, norm="ortho")
    grid = torch.fft.ifft2(angle, dim=(2, 3), norm="ortho")
    return grid.permute(0, 1, 3, 2, 4, 5).reshape(len(target), M_P * M_V * M_H, N_UE, N_SC)


def differentiable_competition_score(
    target_channel: torch.Tensor, prediction: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if target_channel.shape != prediction.shape:
        raise ValueError("target and prediction channel shapes differ")
    batch = len(target_channel)
    target_grid = target_channel.reshape(batch, M_P, M_H, M_V, N_UE, N_SC).permute(
        0, 1, 3, 2, 4, 5
    )
    prediction_grid = prediction.reshape(batch, M_P, M_H, M_V, N_UE, N_SC).permute(
        0, 1, 3, 2, 4, 5
    )

    target_angle = torch.fft.fft2(target_grid, dim=(2, 3), norm="ortho")
    prediction_angle = torch.fft.fft2(prediction_grid, dim=(2, 3), norm="ortho")
    target_pas = torch.sum(torch.abs(target_angle) ** 2, dim=1)
    prediction_pas = torch.sum(torch.abs(prediction_angle) ** 2, dim=1)
    target_pas = target_pas.permute(0, 3, 4, 1, 2).reshape(-1, M_V * M_H)
    prediction_pas = prediction_pas.permute(0, 3, 4, 1, 2).reshape(-1, M_V * M_H)

    target_delay = torch.fft.ifft(target_grid, dim=-1, norm="ortho")
    prediction_delay = torch.fft.ifft(prediction_grid, dim=-1, norm="ortho")
    target_pdp = (torch.abs(target_delay) ** 2).reshape(-1, N_SC)
    prediction_pdp = (torch.abs(prediction_delay) ** 2).reshape(-1, N_SC)

    def cosine_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # Normalize each row by its own maximum before forming the cosine.
        # This preserves scale invariance for physical channel powers as small
        # as 1e-24 while keeping all-zero gradients finite.
        a_scale = torch.amax(torch.abs(a), dim=1, keepdim=True)
        b_scale = torch.amax(torch.abs(b), dim=1, keepdim=True)
        a_safe = torch.where(a_scale > 0, a_scale, torch.ones_like(a_scale))
        b_safe = torch.where(b_scale > 0, b_scale, torch.ones_like(b_scale))
        a_normalized = a / a_safe
        b_normalized = b / b_safe
        numerator = torch.sum(a_normalized * b_normalized, dim=1)
        denominator = torch.sqrt(
            torch.clamp(
                torch.sum(a_normalized * a_normalized, dim=1)
                * torch.sum(b_normalized * b_normalized, dim=1),
                min=1e-12,
            )
        )
        cosine = numerator / denominator
        a_zero = a_scale.squeeze(1) == 0
        b_zero = b_scale.squeeze(1) == 0
        cosine = torch.where(a_zero ^ b_zero, torch.zeros_like(cosine), cosine)
        cosine = torch.where(a_zero & b_zero, torch.ones_like(cosine), cosine)
        return torch.clamp(cosine, min=0.0, max=1.0)

    c1 = torch.mean(cosine_rows(target_pas, prediction_pas))
    c2 = torch.mean(cosine_rows(target_pdp, prediction_pdp))
    error_energy = torch.sum(torch.abs(prediction - target_channel) ** 2)
    target_energy = torch.sum(torch.abs(target_channel) ** 2)
    nmse = error_energy / torch.clamp(target_energy, min=1e-12)
    score = 0.4 * c1 + 0.4 * c2 + 0.2 / (1.0 + nmse)
    return score, {
        "pas": c1,
        "pdp": c2,
        "nmse": nmse,
        "error_energy": error_energy,
        "target_energy": target_energy,
    }
