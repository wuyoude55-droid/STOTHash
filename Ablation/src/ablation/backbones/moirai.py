"""Moirai 1.0 bridges, preserving its official packed masked-token path."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch
from torch import nn

from ..adapters.v3 import V3PatchAdapter
from ..paths import MODELS_ROOT, require_directory
from .layout import flatten_variables, group_patch_embeddings, ungroup_forecast, ungroup_patch_embeddings


def require_moirai_runtime():
    """Use the separately installed official Uni2TS runtime."""
    from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
    from uni2ts.common.torch_util import mask_fill, packed_attention_mask
    return MoiraiModule, MoiraiForecast, mask_fill, packed_attention_mask


def _freeze(module: nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


class MoiraiBridge(nn.Module):
    """Moirai forecasting with an optional V3 pass over context+future tokens.

    Each input variable is an independent univariate Moirai series.  The V3
    adapter receives the resulting tokens as ``[B, context+future, N, D]``;
    future tokens are the same official learned masked tokens used by Moirai.
    """

    def __init__(
        self,
        module: nn.Module,
        *,
        context_length: int,
        horizon: int,
        patch_size: int,
        spatial_adapter: Optional[V3PatchAdapter] = None,
    ) -> None:
        super().__init__()
        if patch_size not in module.patch_sizes:
            raise ValueError(f"Moirai patch_size={patch_size} is not one of {module.patch_sizes}")
        if min(context_length, horizon, patch_size) <= 0:
            raise ValueError("Moirai context_length, horizon, and patch_size must be positive")
        _, forecast_cls, mask_fill, packed_attention_mask = require_moirai_runtime()
        self.module = module
        self.context_length = int(context_length)
        self.horizon = int(horizon)
        self.patch_size = int(patch_size)
        self.spatial_adapter = spatial_adapter
        self._mask_fill = mask_fill
        self._packed_attention_mask = packed_attention_mask
        # Reuse the official conversion/formatting functions without registering
        # a second reference to the already-registered MoiraiModule.
        helper = forecast_cls(
            module=self.module,
            prediction_length=self.horizon,
            context_length=self.context_length,
            patch_size=self.patch_size,
            num_samples=100,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        )
        object.__setattr__(self, "_helper", helper)
        _freeze(self.module)

    @classmethod
    def from_local_pretrained(
        cls,
        *,
        context_length: int,
        horizon: int,
        patch_size: int,
        spatial_adapter: Optional[V3PatchAdapter] = None,
        model_dir: Path = MODELS_ROOT / "moirai-1.0-R-small",
    ) -> "MoiraiBridge":
        module_cls, _, _, _ = require_moirai_runtime()
        module = module_cls.from_pretrained(require_directory(model_dir, "Moirai checkpoint"))
        return cls(
            module,
            context_length=context_length,
            horizon=horizon,
            patch_size=patch_size,
            spatial_adapter=spatial_adapter,
        )

    @property
    def context_tokens(self) -> int:
        return self._helper.context_token_length(self.patch_size)

    @property
    def future_tokens(self) -> int:
        return self._helper.prediction_token_length(self.patch_size)

    def train(self, mode: bool = True):
        super().train(mode)
        self.module.eval()
        return self

    def _prepared_tokens(self, context: torch.Tensor):
        flat, batch_size, num_variables = flatten_variables(context)
        if flat.shape[-1] != self.context_length:
            raise ValueError(f"Expected Moirai context length {self.context_length}, got {flat.shape[-1]}")
        target, observed, sample_id, time_id, variate_id, prediction_mask = self._helper._convert(
            self.patch_size,
            past_target=flat.unsqueeze(-1),
            past_observed_target=torch.ones_like(flat.unsqueeze(-1), dtype=torch.bool),
            past_is_pad=torch.zeros_like(flat, dtype=torch.bool),
        )
        return target, observed, sample_id, time_id, variate_id, prediction_mask, batch_size, num_variables

    def _run_encoder(self, context: torch.Tensor, *, apply_spatial: bool):
        target, observed, sample_id, time_id, variate_id, prediction_mask, batch_size, num_variables = self._prepared_tokens(context)
        loc, scale = self.module.scaler(target, observed * ~prediction_mask.unsqueeze(-1), sample_id, variate_id)
        representations = self.module.in_proj((target - loc) / scale, torch.full_like(time_id, self.patch_size))
        representations = self._mask_fill(representations, prediction_mask, self.module.mask_encoding.weight)
        representations = self.module.encoder(
            representations,
            self._packed_attention_mask(sample_id),
            time_id=time_id,
            var_id=variate_id,
        )
        if apply_spatial and self.spatial_adapter is not None:
            representations, _ = self.spatial_adapter(
                group_patch_embeddings(representations, batch_size, num_variables)
            )
            representations = ungroup_patch_embeddings(representations)
        params = self.module.param_proj(representations, torch.full_like(time_id, self.patch_size))
        distribution = self.module.distr_output.distribution(params, loc=loc, scale=scale)
        return representations, distribution, loc, scale, batch_size, num_variables

    def _point_forecast(
        self,
        distribution,
        batch_size: int,
        num_variables: int,
        num_samples: int,
        *,
        point_aggregation: str = "median",
    ) -> torch.Tensor:
        samples = distribution.sample(torch.Size((num_samples,)))
        formatted = self._helper._format_preds(self.patch_size, samples, target_dim=1)
        if point_aggregation == "median":
            point = formatted.median(dim=1).values
        elif point_aggregation == "mean":
            point = formatted.mean(dim=1)
        else:
            raise ValueError(f"Unsupported Moirai point aggregation: {point_aggregation}")
        # [B*N, samples, H] -> [B, N, H]
        return ungroup_forecast(point, batch_size, num_variables)

    def forward(
        self,
        context: torch.Tensor,
        horizon: Optional[int] = None,
        *,
        num_samples: int = 100,
        point_aggregation: str = "median",
    ) -> torch.Tensor:
        if horizon is not None and horizon != self.horizon:
            raise ValueError("Construct one MoiraiBridge per prediction horizon")
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        _, distribution, _, _, batch_size, num_variables = self._run_encoder(context, apply_spatial=True)
        return self._point_forecast(
            distribution,
            batch_size,
            num_variables,
            num_samples,
            point_aggregation=point_aggregation,
        )
