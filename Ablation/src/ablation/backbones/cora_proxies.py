"""Backbone-specific contracts required by the untouched official CoRA Plugin."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from ..adapters.cora import build_official_cora_plugin
from .layout import flatten_variables, group_patch_embeddings, ungroup_forecast
from .timesfm import TimesFM25Bridge
from .sundial import SundialBridge


CORA_CHUNK_LEN = 96


def _freeze(module: nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


class _PluginModelProxy:
    """The official plugin writes ``use_plugin`` to ``backbone.model``."""

    def __init__(self, owner: "_CoRAProxyBase") -> None:
        self.owner = owner
        self.use_plugin = False

    def denorm_for_plugin(self, values: torch.Tensor) -> torch.Tensor:
        return self.owner.denorm_for_plugin(values)


class _CoRAProxyBase(nn.Module):
    def __init__(self, backbone: nn.Module, *, num_patches: int, patch_size: int, hidden_size: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.model = _PluginModelProxy(self)
        self.num_patches = int(num_patches)
        self.patch_size = int(patch_size)
        self.hidden_size = int(hidden_size)
        _freeze(self.backbone)

    def train(self, mode: bool = True):
        super().train(False)
        self.backbone.eval()
        return self

    def get_settings(self) -> Tuple[int, int, int, int]:
        return self.hidden_size, self.patch_size, self.patch_size, self.num_patches


class TimesFMCoRAProxy(_CoRAProxyBase):
    """Provide TimesFM context embeddings and exact internal-scale restoration."""

    def __init__(self, backbone: TimesFM25Bridge, *, lookback_len: int) -> None:
        patch_size = backbone.patch_length
        if lookback_len % patch_size:
            raise ValueError("CoRA with TimesFM requires a lookback divisible by its patch length")
        super().__init__(
            backbone,
            num_patches=lookback_len // patch_size,
            patch_size=patch_size,
            hidden_size=backbone.hidden_size,
        )
        self.lookback_len = int(lookback_len)
        self._cached_stats: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._cached_batch_size: Optional[int] = None

    def forcast_for_plugin(self, inputs, x_mark_enc=None, dec_inp=None, x_mark_dec=None, device=None):
        del x_mark_enc, dec_inp, x_mark_dec, device
        if inputs.ndim != 3 or inputs.shape[1] != self.lookback_len:
            raise ValueError(f"Expected CoRA input [B, {self.lookback_len}, N]")
        point, hidden, context_mu, context_sigma = self.backbone._forecast_block(
            inputs.permute(0, 2, 1).contiguous()
        )
        if point.shape[-1] < CORA_CHUNK_LEN:
            raise ValueError("TimesFM horizon head is shorter than CoRA's fixed 96-step output")
        batch_size, num_variables = point.shape[:2]
        self._cached_stats = (context_mu[:, -1], context_sigma[:, -1])
        self._cached_batch_size = int(batch_size)
        return (
            point[:, :, :CORA_CHUNK_LEN].permute(0, 2, 1),
            group_patch_embeddings(hidden, batch_size, num_variables).permute(0, 2, 1, 3),
        )

    def denorm_for_plugin(self, values: torch.Tensor) -> torch.Tensor:
        if self._cached_stats is None or self._cached_batch_size is None:
            raise RuntimeError("TimesFM loc/scale cache is unavailable for CoRA output")
        if values.ndim != 3 or values.shape[0] != self._cached_batch_size:
            raise ValueError("CoRA output must match the cached TimesFM batch")
        loc, scale = self._cached_stats
        batch_size, horizon, num_variables = values.shape
        flat = values.permute(0, 2, 1).reshape(batch_size * num_variables, horizon)
        restored = flat * scale[:, None] + loc[:, None]
        return restored.reshape(batch_size, num_variables, horizon).permute(0, 2, 1)


class SundialCoRAProxy(_CoRAProxyBase):
    """Provide Sundial context embeddings; the external input is already standardized."""

    def __init__(self, backbone: SundialBridge, *, lookback_len: int, num_samples: int = 1) -> None:
        patch_size = int(backbone.model.config.input_token_len)
        if lookback_len % patch_size:
            raise ValueError("CoRA with Sundial requires a lookback divisible by its patch length")
        super().__init__(
            backbone,
            num_patches=lookback_len // patch_size,
            patch_size=patch_size,
            hidden_size=int(backbone.model.config.hidden_size),
        )
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        self.lookback_len = int(lookback_len)
        self.num_samples = int(num_samples)

    def forcast_for_plugin(self, inputs, x_mark_enc=None, dec_inp=None, x_mark_dec=None, device=None):
        del x_mark_enc, dec_inp, x_mark_dec, device
        if inputs.ndim != 3 or inputs.shape[1] != self.lookback_len:
            raise ValueError(f"Expected CoRA input [B, {self.lookback_len}, N]")
        context = inputs.permute(0, 2, 1).contiguous()
        flat, batch_size, num_variables = flatten_variables(context)
        hidden = self.backbone.model.model(
            input_ids=flat, use_cache=False, output_attentions=False, output_hidden_states=False, return_dict=True
        ).last_hidden_state
        samples = self.backbone.model.flow_loss.sample(hidden[:, -1, :], num_samples=self.num_samples)
        if samples.shape[-1] < CORA_CHUNK_LEN:
            raise ValueError("Sundial output token length is shorter than CoRA's fixed 96-step output")
        return (
            ungroup_forecast(samples.mean(dim=1)[:, :CORA_CHUNK_LEN], batch_size, num_variables).permute(0, 2, 1),
            group_patch_embeddings(hidden, batch_size, num_variables).permute(0, 2, 1, 3),
        )

    def denorm_for_plugin(self, values: torch.Tensor) -> torch.Tensor:
        return values


class CoRAForecastModel(nn.Module):
    """A frozen proxy plus the unmodified official CoRA Plugin (fixed 96-step head)."""

    def __init__(self, proxy: _CoRAProxyBase, configs, *, alpha: float = 0.5) -> None:
        super().__init__()
        if int(configs.horizon) != CORA_CHUNK_LEN:
            raise ValueError("The official CoRA Plugin must be initialized with its fixed 96-step head")
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.proxy = proxy
        self.plugin = build_official_cora_plugin(proxy, configs)
        self.alpha = float(alpha)

    def train(self, mode: bool = True):
        super().train(mode)
        self.proxy.eval()
        return self

    def _plugin_forward(self, context: torch.Tensor):
        output = self.plugin(context.permute(0, 2, 1).contiguous(), None, None, None)
        if isinstance(output, tuple):
            prediction, contrastive = output
        else:
            prediction, contrastive = output, None
        return prediction.permute(0, 2, 1).contiguous(), contrastive

    def _rolling_forecast(self, context: torch.Tensor, horizon: int, *, collect_auxiliary: bool):
        blocks, auxiliary = [], []
        remaining = int(horizon)
        current = context
        while remaining:
            block, contrastive = self._plugin_forward(current)
            take = min(remaining, CORA_CHUNK_LEN)
            block = block[:, :, :take]
            blocks.append(block)
            if contrastive is not None:
                auxiliary.append(contrastive.mean())
            remaining -= take
            if remaining:
                current = torch.cat([current, block], dim=-1)[..., -context.shape[-1] :]
        prediction = torch.cat(blocks, dim=-1)
        aux = torch.stack(auxiliary).mean() if auxiliary else prediction.sum() * 0.0
        return prediction, aux

    def compute_loss(self, context: torch.Tensor, target: torch.Tensor):
        prediction, contrastive = self._rolling_forecast(context, target.shape[-1], collect_auxiliary=True)
        mse = F.mse_loss(prediction, target)
        mae = F.l1_loss(prediction, target)
        loss = mse + self.alpha * mae + contrastive
        return loss, {"loss": loss.detach(), "forecast_mse": mse.detach(), "forecast_mae": mae.detach(), "contrastive": contrastive.detach()}

    @torch.no_grad()
    def predict(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        prediction, _ = self._rolling_forecast(context, horizon, collect_auxiliary=False)
        return prediction

    def adapter_state_dict(self):
        return {name: value for name, value in self.plugin.state_dict().items() if not name.startswith("fm.")}

    def load_adapter_state_dict(self, state_dict, strict: bool = True):
        result = self.plugin.load_state_dict(state_dict, strict=False)
        missing = [key for key in result.missing_keys if not key.startswith("fm.")]
        if strict and (missing or result.unexpected_keys):
            raise RuntimeError(f"CoRA checkpoint mismatch: missing={missing}, unexpected={result.unexpected_keys}")
        return result

    def forward(self, context: torch.Tensor):
        if context.ndim != 3:
            raise ValueError("Expected context [batch, variables, time]")
        return self.predict(context, CORA_CHUNK_LEN)
