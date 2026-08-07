from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .transforms import channel_to_grid_np


def _cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    numerator = np.sum(a * b, axis=1, dtype=np.float64)
    a_norm2 = np.sum(a * a, axis=1, dtype=np.float64)
    b_norm2 = np.sum(b * b, axis=1, dtype=np.float64)
    denominator = np.sqrt(a_norm2 * b_norm2)
    result = np.zeros_like(numerator)
    valid = denominator > 0
    result[valid] = numerator[valid] / denominator[valid]
    # This convention is explicit because the task document does not define
    # zero-vector cosine behavior. Equal all-zero spectra receive similarity 1.
    both_zero = (a_norm2 == 0) & (b_norm2 == 0)
    result[both_zero] = 1.0
    return np.clip(result, 0.0, 1.0)


@dataclass
class StreamingCompetitionMetrics:
    pas_sum: float = 0.0
    pas_count: int = 0
    pdp_sum: float = 0.0
    pdp_count: int = 0
    error_energy: float = 0.0
    target_energy: float = 0.0
    position_nmse: list[float] = field(default_factory=list)

    def update(self, target: np.ndarray, prediction: np.ndarray) -> None:
        target = np.asarray(target)
        prediction = np.asarray(prediction)
        if target.ndim == 3:
            target = target[None]
            prediction = prediction[None]
        if target.shape != prediction.shape:
            raise ValueError(f"metric shape mismatch: {target.shape} vs {prediction.shape}")
        if not np.isfinite(prediction.real).all() or not np.isfinite(prediction.imag).all():
            raise ValueError("prediction contains NaN or Inf")

        error = np.abs(prediction - target) ** 2
        target_power = np.abs(target) ** 2
        per_error = np.sum(error, axis=(1, 2, 3), dtype=np.float64)
        per_target = np.sum(target_power, axis=(1, 2, 3), dtype=np.float64)
        self.error_energy += float(per_error.sum())
        self.target_energy += float(per_target.sum())
        for err, den in zip(per_error, per_target):
            self.position_nmse.append(float(err / den) if den > 0 else float("nan"))

        target_grid = channel_to_grid_np(target)
        pred_grid = channel_to_grid_np(prediction)

        target_angle = np.fft.fft2(target_grid, axes=(2, 3), norm="ortho")
        pred_angle = np.fft.fft2(pred_grid, axes=(2, 3), norm="ortho")
        target_pas = np.sum(np.abs(target_angle) ** 2, axis=1)
        pred_pas = np.sum(np.abs(pred_angle) ** 2, axis=1)
        # One BS-side PAS vector per position, UE antenna and subcarrier.
        target_pas = target_pas.transpose(0, 3, 4, 1, 2).reshape(-1, 8 * 16)
        pred_pas = pred_pas.transpose(0, 3, 4, 1, 2).reshape(-1, 8 * 16)
        pas_cosine = _cosine_rows(target_pas, pred_pas)
        self.pas_sum += float(pas_cosine.sum())
        self.pas_count += int(len(pas_cosine))

        target_delay = np.fft.ifft(target_grid, axis=-1, norm="ortho")
        pred_delay = np.fft.ifft(pred_grid, axis=-1, norm="ortho")
        target_pdp = np.abs(target_delay) ** 2
        pred_pdp = np.abs(pred_delay) ** 2
        # One PDP vector per position and Tx/Rx antenna pair.
        target_pdp = target_pdp.reshape(-1, target_pdp.shape[-1])
        pred_pdp = pred_pdp.reshape(-1, pred_pdp.shape[-1])
        pdp_cosine = _cosine_rows(target_pdp, pred_pdp)
        self.pdp_sum += float(pdp_cosine.sum())
        self.pdp_count += int(len(pdp_cosine))

    def compute(self) -> dict[str, float | int | str]:
        c1 = self.pas_sum / max(self.pas_count, 1)
        c2 = self.pdp_sum / max(self.pdp_count, 1)
        c3 = self.error_energy / self.target_energy if self.target_energy > 0 else float("inf")
        score = 0.4 * c1 + 0.4 * c2 + 0.2 / (1.0 + c3)
        finite_nmse = np.asarray(self.position_nmse, dtype=np.float64)
        finite_nmse = finite_nmse[np.isfinite(finite_nmse)]
        return {
            "C1_PAS_cosine": float(c1),
            "C2_PDP_cosine": float(c2),
            "C3_global_NMSE": float(c3),
            "composite_score": float(score),
            "position_NMSE_median": float(np.median(finite_nmse))
            if len(finite_nmse)
            else float("nan"),
            "position_NMSE_q90": float(np.quantile(finite_nmse, 0.9))
            if len(finite_nmse)
            else float("nan"),
            "num_positions": len(self.position_nmse),
            "pas_vectors": self.pas_count,
            "pdp_vectors": self.pdp_count,
            "zero_cosine_convention": "both_zero=1, exactly_one_zero=0",
            "pas_polarization_convention": "sum power over two BS polarizations",
        }
