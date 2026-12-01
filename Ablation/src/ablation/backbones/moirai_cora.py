"""Moirai-specific official CoRA proxy."""

from __future__ import annotations

from typing import Optional

import torch

from .cora_proxies import CORA_CHUNK_LEN, _CoRAProxyBase
from .layout import group_patch_embeddings, ungroup_forecast
from .moirai import MoiraiBridge


class MoiraiCoRAProxy(_CoRAProxyBase):
    """Expose frozen Moirai context embeddings through CoRA's official contract."""

    def __init__(self, bridge: MoiraiBridge) -> None:
        if bridge.horizon != CORA_CHUNK_LEN:
            raise ValueError("Moirai CoRA requires a 96-step bridge because the official CoRA head is fixed at 96")
        if bridge.context_length % bridge.patch_size:
            raise ValueError("Moirai CoRA requires context_length divisible by its patch size")
        super().__init__(
            bridge,
            num_patches=bridge.context_tokens,
            patch_size=bridge.patch_size,
            hidden_size=int(bridge.module.d_model),
        )
        self.bridge = bridge
        self._cached_loc_scale: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._cached_batch_size: Optional[int] = None

    def forcast_for_plugin(self, inputs, x_mark_enc=None, dec_inp=None, x_mark_dec=None, device=None):
        del x_mark_enc, dec_inp, x_mark_dec, device
        if inputs.ndim != 3 or inputs.shape[1] != self.bridge.context_length:
            raise ValueError(f"Expected CoRA input [B, {self.bridge.context_length}, N]")
        context = inputs.permute(0, 2, 1).contiguous()
        representations, distribution, loc, scale, batch_size, num_variables = self.bridge._run_encoder(
            context, apply_spatial=False
        )
        point = self.bridge._point_forecast(distribution, batch_size, num_variables, num_samples=1)
        self._cached_loc_scale = (loc[:, 0, 0], scale[:, 0, 0])
        self._cached_batch_size = batch_size
        context_hidden = representations[:, : self.bridge.context_tokens]
        return (
            point.permute(0, 2, 1).contiguous(),
            group_patch_embeddings(context_hidden, batch_size, num_variables).permute(0, 2, 1, 3),
        )

    def denorm_for_plugin(self, values: torch.Tensor) -> torch.Tensor:
        if self._cached_loc_scale is None or self._cached_batch_size is None:
            raise RuntimeError("Moirai loc/scale cache is unavailable for CoRA output")
        if values.ndim != 3 or values.shape[0] != self._cached_batch_size:
            raise ValueError("CoRA output must match the cached Moirai batch")
        loc, scale = self._cached_loc_scale
        batch_size, horizon, num_variables = values.shape
        flat = values.permute(0, 2, 1).reshape(batch_size * num_variables, horizon)
        restored = flat * scale[:, None] + loc[:, None]
        return restored.reshape(batch_size, num_variables, horizon).permute(0, 2, 1)
