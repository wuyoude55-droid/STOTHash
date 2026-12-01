"""Official TimesFM 2.5 fused-QKV bridge with optional V3 patch adaptation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch import nn

from ..adapters.v3 import V3PatchAdapter
from ..paths import MODELS_ROOT, require_directory
from .layout import flatten_variables, group_patch_embeddings, ungroup_forecast, ungroup_patch_embeddings


def _freeze(module: nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


class TimesFM25Bridge(nn.Module):
    """TimesFM 2.5 using its official fused-QKV PyTorch implementation.

    The official 2.5 checkpoint does not match Transformers' old split-QKV
    implementation.  This bridge therefore uses ``timesfm.TimesFM_2p5_200M_torch``
    and changes context patch embeddings only between the transformer stack and
    its unchanged point prediction head.
    """

    def __init__(self, core: nn.Module, *, spatial_adapter: Optional[V3PatchAdapter] = None) -> None:
        super().__init__()
        self.core = core
        self.spatial_adapter = spatial_adapter
        _freeze(self.core)

    @classmethod
    def from_local_pretrained(
        cls,
        *,
        spatial_adapter: Optional[V3PatchAdapter] = None,
        model_dir: Path = MODELS_ROOT / "timesfm-2.5-200m-pytorch",
    ) -> "TimesFM25Bridge":
        from timesfm import TimesFM_2p5_200M_torch

        wrapper = TimesFM_2p5_200M_torch.from_pretrained(
            require_directory(model_dir, "TimesFM 2.5 checkpoint"), torch_compile=False
        )
        return cls(wrapper.model, spatial_adapter=spatial_adapter)

    @property
    def patch_length(self) -> int:
        return int(self.core.p)

    @property
    def block_horizon(self) -> int:
        return int(self.core.o)

    @property
    def hidden_size(self) -> int:
        return int(self.core.md)

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.eval()
        return self

    def _encode_context(self, context: torch.Tensor):
        """Run TimesFM's official prefill normalization and transformer stack."""
        from timesfm.torch import util

        flat, batch_size, num_variables = flatten_variables(context)
        if flat.shape[-1] % self.patch_length:
            raise ValueError(f"TimesFM context length must be divisible by patch_length={self.patch_length}")
        patched = flat.reshape(flat.shape[0], -1, self.patch_length)
        masks = torch.zeros_like(patched, dtype=torch.bool)
        n = torch.zeros(flat.shape[0], device=flat.device)
        mu = torch.zeros_like(n)
        sigma = torch.zeros_like(n)
        patch_mu, patch_sigma = [], []
        for index in range(patched.shape[1]):
            (n, mu, sigma), _ = util.update_running_stats(n, mu, sigma, patched[:, index], masks[:, index])
            patch_mu.append(mu)
            patch_sigma.append(sigma)
        context_mu = torch.stack(patch_mu, dim=1)
        context_sigma = torch.stack(patch_sigma, dim=1)
        normalized = util.revin(patched, context_mu, context_sigma, reverse=False)
        (_, hidden, _, _), _ = self.core(normalized, masks)
        return hidden, context_mu, context_sigma, batch_size, num_variables

    def _forecast_block(self, context: torch.Tensor):
        from timesfm.torch import util

        hidden, context_mu, context_sigma, batch_size, num_variables = self._encode_context(context)
        if self.spatial_adapter is not None:
            hidden, _ = self.spatial_adapter(group_patch_embeddings(hidden, batch_size, num_variables))
            hidden = ungroup_patch_embeddings(hidden)
        normalized_output = self.core.output_projection_point(hidden)
        output = util.revin(normalized_output, context_mu, context_sigma, reverse=True)
        output = output.reshape(output.shape[0], -1, self.block_horizon, self.core.q)
        return ungroup_forecast(output[:, -1, :, self.core.aridx], batch_size, num_variables), hidden, context_mu, context_sigma

    def forward(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        context_length = context.shape[-1]
        generated, remaining, current_context = [], horizon, context
        while remaining:
            block, _, _, _ = self._forecast_block(current_context)
            take = min(remaining, block.shape[-1])
            generated.append(block[:, :, :take])
            remaining -= take
            if remaining:
                current_context = torch.cat([current_context, block], dim=-1)[..., -context_length:]
        return torch.cat(generated, dim=-1)
