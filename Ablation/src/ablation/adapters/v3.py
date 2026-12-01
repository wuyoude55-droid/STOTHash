"""Representation-space bridge for the existing Chronos Spatial V3 encoder."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from torch import nn

from ..paths import CHRONOS_V3_ROOT, require_directory


def _load_v3_module():
    source = require_directory(CHRONOS_V3_ROOT, "Chronos Spatial V3 source") / "modeling.py"
    module_name = "ablation_chronos_spatial_v3"
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import V3 encoder from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class V3PatchAdapter(nn.Module):
    """Apply V3 to patch embeddings shaped ``[batch, patches, variables, hidden]``.

    For Moirai this is used on context plus masked-future patch tokens.  Sundial
    and TimesFM expose context tokens only, so their bridges pass all context
    tokens here and decode from the resulting last patch token.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_layers: int,
        max_patches: int,
        dropout: float = 0.1,
        cross_residual_scale: float = 0.1,
        hash_top_k: int = 4,
    ) -> None:
        super().__init__()
        if min(hidden_size, intermediate_size, num_layers, max_patches, hash_top_k) <= 0:
            raise ValueError("V3 dimensions and layer counts must be positive")
        v3 = _load_v3_module()
        config = v3.Chronos2SpatialConfig(
            lookback_len=1,
            pred_len=1,
            max_num_variables=2048,
            cross_mode="selective",
            num_cross_layers=num_layers,
            cross_residual_scale=cross_residual_scale,
            cross_intermediate_size=intermediate_size,
            dropout=dropout,
            selective_ratio=1.0,
            hash_top_k=hash_top_k,
            hash_position_limit=max_patches,
        )
        self.max_patches = max_patches
        self.encoder = v3.HashRoutedPatchSpatialEncoder(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dropout=dropout,
            num_layers=num_layers,
            cross_residual_scale=cross_residual_scale,
            config=config,
        )

    def forward(self, patch_embeddings: torch.Tensor) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        if patch_embeddings.ndim != 4:
            raise ValueError("Expected patch embeddings [batch, patches, variables, hidden]")
        if patch_embeddings.shape[1] > self.max_patches:
            raise ValueError(
                f"Got {patch_embeddings.shape[1]} patches, above configured max_patches={self.max_patches}"
            )
        return self.encoder(patch_embeddings)
