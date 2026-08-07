from __future__ import annotations

from typing import Iterable

import numpy as np


M_P = 2
M_V = 8
M_H = 16
N_UE = 4
N_SC = 192
M_BS = M_P * M_V * M_H

# A 24-tap cyclic window identified from train-only diagnostics. In ordinary
# array order this is [183..191, 0..14], i.e. a contiguous window around the
# circular zero-delay boundary.
DEFAULT_DELAY_INDICES = np.concatenate(
    [np.arange(183, 192, dtype=np.int64), np.arange(0, 15, dtype=np.int64)]
)


def parse_delay_indices(value: str | Iterable[int] | None) -> np.ndarray:
    if value is None:
        return DEFAULT_DELAY_INDICES.copy()
    if isinstance(value, str):
        indices = np.array([int(x.strip()) for x in value.split(",")], dtype=np.int64)
    else:
        indices = np.array(list(value), dtype=np.int64)
    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("delay indices must be a non-empty one-dimensional list")
    if np.any(indices < 0) or np.any(indices >= N_SC):
        raise ValueError(f"delay indices must be in [0, {N_SC - 1}]")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("delay indices contain duplicates")
    return indices


def channel_to_grid_np(channel: np.ndarray) -> np.ndarray:
    """Convert (..., 256, 4, 192) to (..., 2, 8, 16, 4, 192).

    The verified flattening is:
        m = polarization * 128 + horizontal * 8 + vertical.
    """
    channel = np.asarray(channel)
    if channel.shape[-3:] != (M_BS, N_UE, N_SC):
        raise ValueError(f"unexpected channel shape: {channel.shape}")
    lead = channel.shape[:-3]
    shaped = channel.reshape(*lead, M_P, M_H, M_V, N_UE, N_SC)
    base = len(lead)
    axes = list(range(base)) + [base, base + 2, base + 1, base + 3, base + 4]
    return shaped.transpose(axes)


def grid_to_channel_np(grid: np.ndarray) -> np.ndarray:
    """Convert (..., 2, 8, 16, 4, 192) back to (..., 256, 4, 192)."""
    grid = np.asarray(grid)
    if grid.shape[-5:] != (M_P, M_V, M_H, N_UE, N_SC):
        raise ValueError(f"unexpected grid shape: {grid.shape}")
    lead = grid.shape[:-5]
    base = len(lead)
    axes = list(range(base)) + [base, base + 2, base + 1, base + 3, base + 4]
    shaped = grid.transpose(axes)
    return shaped.reshape(*lead, M_BS, N_UE, N_SC)


def complex_to_real_vector(value: np.ndarray) -> np.ndarray:
    flat = np.asarray(value).reshape(*value.shape[:-5], -1)
    return np.concatenate([flat.real, flat.imag], axis=-1).astype(np.float32, copy=False)


def real_vector_to_complex_crop(vector: np.ndarray, num_delays: int) -> np.ndarray:
    vector = np.asarray(vector)
    complex_size = M_P * M_V * M_H * N_UE * num_delays
    if vector.shape[-1] != 2 * complex_size:
        raise ValueError(
            f"expected final dimension {2 * complex_size}, got {vector.shape[-1]}"
        )
    real = vector[..., :complex_size]
    imag = vector[..., complex_size:]
    return (real + 1j * imag).reshape(
        *vector.shape[:-1], M_P, M_V, M_H, N_UE, num_delays
    )


def channel_to_normalized_target_np(
    channel: np.ndarray,
    delay_indices: np.ndarray,
    rms_floor: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform channels to normalized cropped angle-delay real vectors.

    Returns:
        target: (..., 2 * 2 * 8 * 16 * 4 * num_delays), float32
        log10_rms: (...,), float32, using full-channel RMS
        retained_energy: (...,), float64, crop energy / full energy
    """
    original = np.asarray(channel)
    if original.ndim == 3:
        original = original[None, ...]
        squeeze = True
    elif original.ndim == 4:
        squeeze = False
    else:
        raise ValueError(f"expected 3D or 4D channel, got {original.shape}")

    power = np.mean(np.abs(original) ** 2, axis=(1, 2, 3), dtype=np.float64)
    rms = np.sqrt(power)
    safe_rms = np.maximum(rms, rms_floor)

    grid = channel_to_grid_np(original)
    angle = np.fft.fft2(grid, axes=(2, 3), norm="ortho")
    angle_delay = np.fft.ifft(angle, axis=-1, norm="ortho")
    crop = angle_delay[..., delay_indices]
    crop_power = np.sum(np.abs(crop) ** 2, axis=(1, 2, 3, 4, 5), dtype=np.float64)
    full_power = np.sum(np.abs(angle_delay) ** 2, axis=(1, 2, 3, 4, 5), dtype=np.float64)
    retained = np.divide(
        crop_power,
        full_power,
        out=np.ones_like(crop_power),
        where=full_power > 0,
    )
    normalized = crop / safe_rms.reshape(-1, 1, 1, 1, 1, 1)
    target = complex_to_real_vector(normalized)
    log_rms = np.log10(safe_rms).astype(np.float32)
    if squeeze:
        return target[0], log_rms[0], retained[0]
    return target, log_rms, retained


def normalized_target_to_channel_np(
    target: np.ndarray,
    log10_rms: np.ndarray | float,
    delay_indices: np.ndarray,
) -> np.ndarray:
    """Decode normalized real vectors into frequency-domain complex channels."""
    target = np.asarray(target)
    if target.ndim == 1:
        target = target[None, ...]
        squeeze = True
    elif target.ndim == 2:
        squeeze = False
    else:
        raise ValueError(f"expected 1D or 2D target, got {target.shape}")
    log10_rms = np.asarray(log10_rms, dtype=np.float32).reshape(-1)
    if len(log10_rms) == 1 and len(target) > 1:
        log10_rms = np.repeat(log10_rms, len(target))
    if len(log10_rms) != len(target):
        raise ValueError("target and log10_rms batch sizes differ")

    crop = real_vector_to_complex_crop(target, len(delay_indices)).astype(np.complex64)
    crop *= np.power(10.0, log10_rms, dtype=np.float32).reshape(-1, 1, 1, 1, 1, 1)
    angle_delay = np.zeros(
        (len(target), M_P, M_V, M_H, N_UE, N_SC), dtype=np.complex64
    )
    angle_delay[..., delay_indices] = crop
    angle = np.fft.fft(angle_delay, axis=-1, norm="ortho")
    grid = np.fft.ifft2(angle, axes=(2, 3), norm="ortho").astype(np.complex64)
    channel = grid_to_channel_np(grid)
    return channel[0] if squeeze else channel


def raw_position_features(positions: np.ndarray, bs_position: np.ndarray) -> np.ndarray:
    positions = np.asarray(positions, dtype=np.float32)
    bs = np.asarray(bs_position, dtype=np.float32).reshape(1, 3)
    delta = positions - bs
    distance = np.linalg.norm(delta, axis=1, keepdims=True)
    horizontal = np.linalg.norm(delta[:, :2], axis=1, keepdims=True)
    azimuth = np.arctan2(delta[:, 1:2], delta[:, 0:1])
    elevation = np.arctan2(delta[:, 2:3], np.maximum(horizontal, 1e-8))
    return np.concatenate(
        [
            positions,
            delta,
            distance,
            np.sin(azimuth),
            np.cos(azimuth),
            np.sin(elevation),
            np.cos(elevation),
        ],
        axis=1,
    ).astype(np.float32)


def fit_feature_normalizer(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(features, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(features, axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def normalize_features(
    features: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    return ((features - mean) / std).astype(np.float32)
