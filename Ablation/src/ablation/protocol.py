"""The currently agreed, backbone-independent experiment guarantees.

Only these are intentionally fixed at this stage:
1. fit normalization statistics on the training split only;
2. report MSE/MAE in standardized space;
3. select a checkpoint using the smallest validation MSE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch


@dataclass
class TrainOnlyStandardizer:
    """Feature-wise standardizer for tensors shaped ``[..., variables]``."""

    eps: float = 1e-6
    mean: torch.Tensor | None = None
    std: torch.Tensor | None = None

    def fit(self, train_values: torch.Tensor) -> "TrainOnlyStandardizer":
        if train_values.ndim < 2:
            raise ValueError("train_values must have time and variable dimensions")
        flat = train_values.reshape(-1, train_values.shape[-1])
        self.mean = flat.mean(dim=0)
        self.std = flat.std(dim=0, unbiased=False).clamp_min(self.eps)
        return self

    def _statistics_for(self, values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mean is None or self.std is None:
            raise RuntimeError("Call fit(train_values) before transforming a split")
        if values.shape[-1] != self.mean.numel():
            raise ValueError("Variable dimension does not match fitted training statistics")
        return self.mean.to(values), self.std.to(values)

    def transform(self, values: torch.Tensor) -> torch.Tensor:
        mean, std = self._statistics_for(values)
        return (values - mean) / std

    def inverse_transform(self, values: torch.Tensor) -> torch.Tensor:
        mean, std = self._statistics_for(values)
        return values * std + mean

    def state_dict(self) -> Dict[str, torch.Tensor | float]:
        if self.mean is None or self.std is None:
            raise RuntimeError("Cannot save an unfitted standardizer")
        return {"mean": self.mean, "std": self.std, "eps": self.eps}


def standardized_mse_mae(prediction: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Return the paper metrics without inverse transformation."""
    if prediction.shape != target.shape:
        raise ValueError(f"Shape mismatch: prediction={prediction.shape}, target={target.shape}")
    error = prediction - target
    return {"mse": error.square().mean(), "mae": error.abs().mean()}


def is_better_validation_checkpoint(candidate_mse: float, best_mse: float | None) -> bool:
    """The sole selection rule used by the initial ablation runner."""
    return best_mse is None or candidate_mse < best_mse
