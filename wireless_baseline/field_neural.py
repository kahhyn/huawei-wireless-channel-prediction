from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


class LowRankChannelResidualField(nn.Module):
    """Coordinate-conditioned low-rank correction to cached v2 predictions.

    The PCA basis is fit on leave-one-out training residuals only.  The network
    predicts standardized PCA coefficients from a global map feature and local
    neighbour context.  ``residual_scale_raw`` starts at zero, so the decoded
    channel target is exactly the cached v2 target at initialization.
    """

    def __init__(
        self,
        map_feature_dim: int,
        context_feature_dim: int,
        residual_mean: np.ndarray | torch.Tensor,
        components: np.ndarray | torch.Tensor,
        latent_mean: np.ndarray | torch.Tensor,
        latent_std: np.ndarray | torch.Tensor,
        *,
        hidden_dim: int = 64,
        map_hidden_dim: int = 48,
        map_frequencies: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0),
        max_residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        components_t = torch.as_tensor(components, dtype=torch.float32)
        residual_mean_t = torch.as_tensor(residual_mean, dtype=torch.float32)
        latent_mean_t = torch.as_tensor(latent_mean, dtype=torch.float32)
        latent_std_t = torch.as_tensor(latent_std, dtype=torch.float32)
        if components_t.ndim != 2:
            raise ValueError("components must have shape (rank, target_dimension)")
        rank, target_dimension = components_t.shape
        if residual_mean_t.shape != (target_dimension,):
            raise ValueError("residual_mean shape differs from PCA target dimension")
        if latent_mean_t.shape != (rank,) or latent_std_t.shape != (rank,):
            raise ValueError("latent statistics shape differs from PCA rank")
        if map_feature_dim < 1 or context_feature_dim < 1:
            raise ValueError("feature dimensions must be positive")
        if not map_frequencies:
            raise ValueError("at least one map frequency is required")

        self.map_feature_dim = map_feature_dim
        self.context_feature_dim = context_feature_dim
        self.rank = rank
        self.target_dimension = target_dimension
        self.hidden_dim = hidden_dim
        self.map_hidden_dim = map_hidden_dim
        self.max_residual_scale = max_residual_scale
        self.register_buffer("residual_mean", residual_mean_t)
        self.register_buffer("components", components_t)
        self.register_buffer("latent_mean", latent_mean_t)
        self.register_buffer("latent_std", latent_std_t)
        self.register_buffer(
            "map_frequencies",
            torch.tensor(tuple(map_frequencies), dtype=torch.float32),
        )

        expanded_map_dim = map_feature_dim * (1 + 2 * len(map_frequencies))
        self.map_encoder = nn.Sequential(
            nn.Linear(expanded_map_dim, map_hidden_dim),
            nn.SiLU(),
            nn.Linear(map_hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(context_feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.coefficient_head = nn.Linear(hidden_dim, rank)
        self.residual_scale_raw = nn.Parameter(torch.tensor(0.0))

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

    def forward(
        self,
        base_target: torch.Tensor,
        base_log_rms: torch.Tensor,
        map_features: torch.Tensor,
        context_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if base_target.ndim != 2 or base_target.shape[1] != self.target_dimension:
            raise ValueError(
                f"base_target must have shape (batch, {self.target_dimension})"
            )
        if context_features.ndim != 2 or context_features.shape[1] != self.context_feature_dim:
            raise ValueError(
                "context_features must have shape "
                f"(batch, {self.context_feature_dim})"
            )
        map_state = self.map_encoder(self._expanded_map_features(map_features))
        context_state = self.context_encoder(context_features)
        fused = self.fusion(map_state + context_state + map_state * context_state)
        standardized_coefficients = self.coefficient_head(fused)
        coefficients = (
            standardized_coefficients * self.latent_std + self.latent_mean
        )
        decoded_residual = self.residual_mean + coefficients @ self.components
        residual_scale = self.max_residual_scale * torch.tanh(
            self.residual_scale_raw
        )
        prediction_target = base_target + residual_scale * decoded_residual
        diagnostics = {
            "residual_scale": residual_scale,
            "decoded_residual_rms": torch.sqrt(
                torch.mean(decoded_residual**2) + 1e-12
            ),
            "applied_residual_rms": torch.sqrt(
                torch.mean((residual_scale * decoded_residual) ** 2) + 1e-12
            ),
            "standardized_coefficient_rms": torch.sqrt(
                torch.mean(standardized_coefficients**2) + 1e-12
            ),
        }
        return (
            prediction_target,
            base_log_rms,
            standardized_coefficients,
            diagnostics,
        )
