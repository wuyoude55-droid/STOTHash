"""Sundial bridge with an optional V3 representation-space adapter."""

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


class SundialBridge(nn.Module):
    """Use Sundial context-patch states and its unchanged TimeFlow sampler.

    Official Sundial selects its last context patch state before TimeFlow.  The
    V3 path enhances all context patches and retains only the enhanced final
    state for the same official sampler.
    """

    def __init__(self, model: nn.Module, *, spatial_adapter: Optional[V3PatchAdapter] = None) -> None:
        super().__init__()
        self.model = model
        self.spatial_adapter = spatial_adapter
        _freeze(self.model)

    @classmethod
    def from_local_pretrained(
        cls,
        *,
        spatial_adapter: Optional[V3PatchAdapter] = None,
        model_dir: Path = MODELS_ROOT / "sundial-base-128m",
        torch_dtype: Optional[torch.dtype] = None,
    ) -> "SundialBridge":
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            require_directory(model_dir, "Sundial checkpoint"), trust_remote_code=True, torch_dtype=torch_dtype
        )
        return cls(model, spatial_adapter=spatial_adapter)

    @property
    def max_horizon(self) -> int:
        return int(max(self.model.config.output_token_lens))

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()
        return self

    def forward(self, context: torch.Tensor, horizon: int, *, num_samples: int = 1) -> torch.Tensor:
        """Return a point forecast ``[B, N, horizon]`` as the sample mean."""
        if horizon <= 0 or horizon > self.max_horizon:
            raise ValueError(f"Sundial horizon must be in [1, {self.max_horizon}]")
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        flat, batch_size, num_variables = flatten_variables(context)
        hidden = self.model.model(
            input_ids=flat, use_cache=False, output_attentions=False, output_hidden_states=False, return_dict=True
        ).last_hidden_state
        if self.spatial_adapter is not None:
            hidden, _ = self.spatial_adapter(group_patch_embeddings(hidden, batch_size, num_variables))
            hidden = ungroup_patch_embeddings(hidden)
        samples = self.model.flow_loss.sample(hidden[:, -1, :], num_samples=num_samples)
        return ungroup_forecast(samples.mean(dim=1)[:, :horizon], batch_size, num_variables)
