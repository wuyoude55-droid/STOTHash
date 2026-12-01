"""AdaPTS around any frozen backbone using the common [B, N, L] interface."""

from __future__ import annotations

import torch
from torch import nn

from .adapts import AdaPTSChannelAdapter


class AdaPTSForecastModel(nn.Module):
    """Official dropoutLinearAE channel adapter plus one frozen backbone."""

    def __init__(self, adapter: AdaPTSChannelAdapter, backbone: nn.Module, *, horizon: int) -> None:
        super().__init__()
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        self.adapter = adapter
        self.backbone = backbone
        self.horizon = int(horizon)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        return self.adapter(context, lambda latent: self.backbone(latent, self.horizon))
