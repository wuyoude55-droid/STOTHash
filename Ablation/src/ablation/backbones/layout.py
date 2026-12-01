"""Tensor layouts shared by univariate foundation-model bridges."""

from __future__ import annotations

import torch


def flatten_variables(context: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Convert ``[B, N, L]`` windows to independent ``[B*N, L]`` series."""
    if context.ndim != 3:
        raise ValueError("Expected context shaped [batch, variables, time]")
    batch_size, num_variables, _ = context.shape
    return context.reshape(batch_size * num_variables, -1), batch_size, num_variables


def group_patch_embeddings(hidden: torch.Tensor, batch_size: int, num_variables: int) -> torch.Tensor:
    """Convert ``[B*N, P, D]`` states to V3 layout ``[B, P, N, D]``."""
    if hidden.ndim != 3 or hidden.shape[0] != batch_size * num_variables:
        raise ValueError("Unexpected independent patch embedding shape")
    return hidden.reshape(batch_size, num_variables, hidden.shape[1], hidden.shape[2]).permute(0, 2, 1, 3)


def ungroup_patch_embeddings(grouped: torch.Tensor) -> torch.Tensor:
    """Convert V3 layout ``[B, P, N, D]`` back to ``[B*N, P, D]``."""
    if grouped.ndim != 4:
        raise ValueError("Expected grouped patch embeddings [batch, patches, variables, hidden]")
    return grouped.permute(0, 2, 1, 3).reshape(-1, grouped.shape[1], grouped.shape[3])


def ungroup_forecast(forecast: torch.Tensor, batch_size: int, num_variables: int) -> torch.Tensor:
    """Convert independent ``[B*N, H]`` forecasts back to ``[B, N, H]``."""
    if forecast.ndim != 2 or forecast.shape[0] != batch_size * num_variables:
        raise ValueError("Unexpected independent forecast shape")
    return forecast.reshape(batch_size, num_variables, forecast.shape[-1])
