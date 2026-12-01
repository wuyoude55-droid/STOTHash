"""Input-space AdaPTS bridge using the untouched official dropoutLinearAE."""

from __future__ import annotations

import sys

import torch
from torch import nn

from ..paths import ADAPTS_ROOT, require_directory


def _official_multichannel_projector():
    if ADAPTS_ROOT.is_dir():
        source_root_string = str(ADAPTS_ROOT / "src")
        if source_root_string not in sys.path:
            sys.path.insert(0, source_root_string)
    from adapts.adapters import MultichannelProjector

    return MultichannelProjector


class AdaPTSChannelAdapter(nn.Module):
    """Official AdaPTS ``dropoutLinearAE`` mapping for ``[B, channels, time]``.

    The adapter learns an encoder from observed channels to latent channels and a
    decoder from latent forecasts back to the original channels.  The forecasting
    backbone itself remains external and frozen by the caller.
    """

    def __init__(
        self,
        *,
        num_channels: int,
        latent_channels: int,
        context_length: int,
        forecast_horizon: int,
        device: str | torch.device,
        use_revin: bool = False,
    ) -> None:
        super().__init__()
        if min(num_channels, latent_channels, context_length, forecast_horizon) <= 0:
            raise ValueError("AdaPTS dimensions must be positive")
        projector_cls = _official_multichannel_projector()
        self.projector = projector_cls(
            num_channels=num_channels,
            new_num_channels=latent_channels,
            base_projector="dropoutLinearAE",
            device=str(device),
            use_revin=use_revin,
            context_length=context_length,
            forecast_horizon=forecast_horizon,
        )
        # Register the official trainable module with PyTorch.  The official
        # projector is intentionally retained unchanged and delegates to it.
        self.autoencoder = self.projector.base_projector_

    def encode(self, context: torch.Tensor) -> torch.Tensor:
        return self.projector.transform_torch(context)

    def decode(self, latent_forecast: torch.Tensor) -> torch.Tensor:
        return self.projector.inverse_transform_torch(latent_forecast)

    def forward(self, context: torch.Tensor, backbone_forecast) -> torch.Tensor:
        return self.decode(backbone_forecast(self.encode(context)))
