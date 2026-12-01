"""Frozen native Toto/TiRex backbones with the existing STOTHash patch adapter.

Official model sources and pretrained readouts are never edited. The public
inference decorators are bypassed only to allow gradients through the adapter
and the frozen readout; every backbone parameter remains frozen and in eval.
"""
from __future__ import annotations

import contextlib
import importlib.util
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("STOTHASH_NATIVE_MODELS_ROOT", HERE.parent / "external" / "native_models")).expanduser().resolve()
REFERENCE = HERE / "reference"


def reference_module(name, filename):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REFERENCE / filename)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def adapter_config(horizon, seed=2024):
    core = reference_module("native_transfer_stothash", "modeling.py")
    return core.Chronos2SpatialConfig(
        lookback_len=256, pred_len=horizon, max_num_variables=4096,
        freeze_chronos2=True, cross_mode="selective", chronos_group_mode="sample",
        num_cross_layers=2, cross_residual_scale=.1, residual_mode="zero_init",
        cross_intermediate_size=3072, dropout=.1, hash_top_k=4,
        hash_code_dim=128, hash_hidden_dim=128, hash_softsign_gamma=64.,
        hash_position_limit=64, hash_gate_lambda=.25,
        relation_teacher="ot", teacher_seed=seed, code_style="hash",
        eval_code_mode="binary", ot_pairs_per_sample=16,
        transport_sinkhorn_iters=5, transport_sinkhorn_epsilon=.1,
        ot_similarity_scale=.5, ot_loss_weight=.4, ot_rank_loss_weight=.1,
        ot_rank_margin=.1, hash_balance_loss_weight=.1,
        hash_quantization_loss_weight=.1, hash_decorrelation_loss_weight=.01,
        spatial_neighbor_chunk_size=4,
    )


class FrozenNative(nn.Module):
    """Some native kernels inspect global grad mode, not requires_grad flags."""
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        with torch.no_grad():
            return self.module(*args, **kwargs)


class NativeSTOTHash(nn.Module):
    def __init__(self, backbone, horizon, *, seed=2024, device="cuda"):
        super().__init__()
        self.backbone_name = backbone
        self.horizon = int(horizon)
        self.config = adapter_config(horizon, seed)
        self.adapter_enabled = True
        self._batch_shape = None
        self.last_patch_shape = None
        if backbone == "toto":
            root = MODELS / "Toto2"
            sys.path[:0] = [str(root / "source/toto2"), str(root / "source/dd_unit_scaling")]
            from toto2 import Toto2Model
            self.backbone = Toto2Model.from_pretrained(
                str(root / "checkpoints/Toto-2.0-313m"), map_location="cpu", strict=True,
            ).to(device).eval()
            hidden = self.backbone.config.d_model
            self.quantile_levels = tuple(self.backbone.output_head.knots)
            self.pad_context = None
        elif backbone == "tirex":
            root = MODELS / "TiRex2"
            sys.path.insert(0, str(root / "source/src"))
            # Python 3.14's OEM decoder fails for compiler diagnostics in the
            # desktop host's non-console process. This changes diagnostic text
            # decoding only; it does not change compiler flags or model math.
            import torch.utils.cpp_extension as extension
            extension.SUBPROCESS_DECODE_ARGS = ("utf-8", "replace")
            from tirex2 import load_model
            self.backbone = load_model(
                str(root / "checkpoints/TiRex-2"), device=device,
            ).model.eval()
            hidden = self.backbone.embedding_dim
            self.quantile_levels = tuple(float(q) for q in self.backbone.quantiles)
            self.pad_context = True
        else:
            raise ValueError(backbone)
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        if backbone == "toto":
            # Its forward hook executes after this wrapper exits no_grad, so
            # the adapter and downstream head still build the training graph.
            self.backbone.transformer = FrozenNative(self.backbone.transformer)
        else:
            # FlashRNN chooses inference/training kernels by global grad mode.
            # No recurrent backward is needed for a genuinely frozen backbone.
            for index in range(len(self.backbone.stack)):
                self.backbone.stack[index] = FrozenNative(self.backbone.stack[index])
        core = reference_module("native_transfer_stothash", "modeling.py")
        self.spatial_encoder = core.HashRoutedPatchSpatialEncoder(
            hidden_size=hidden, intermediate_size=3072, dropout=.1,
            num_layers=2, cross_residual_scale=.1, config=self.config,
        ).to(device)
        self.median_index = min(range(len(self.quantile_levels)),
                                key=lambda i: abs(self.quantile_levels[i] - .5))
        self.config.hidden_size = hidden
        self.config.input_patch_size = 32
        self.config.input_patch_stride = 32
        self.config.output_patch_size = 32
        self.config.num_quantiles = len(self.quantile_levels)
        self.config.median_quantile_index = self.median_index
        if backbone == "toto":
            self._handle = self.backbone.transformer.register_forward_hook(self._toto_hook)
        else:
            self._handle = self.backbone.output_patch_embedding.register_forward_pre_hook(self._tirex_hook)
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.spatial_encoder.train(mode)
        return self

    @contextlib.contextmanager
    def without_adapter(self):
        old = self.adapter_enabled
        self.adapter_enabled = False
        try:
            yield
        finally:
            self.adapter_enabled = old

    def _adapt(self, patches):
        self.last_patch_shape = list(patches.shape)
        adapted, _ = self.spatial_encoder(patches)
        return adapted

    def _toto_hook(self, module, inputs, output):
        if not self.adapter_enabled:
            return output
        if output.ndim != 4 or tuple(output.shape[:2]) != self._batch_shape:
            raise RuntimeError(f"Unexpected Toto hidden layout: {output.shape}")
        # Official transformer uses [B,N,P,D]; STOTHash uses [B,P,N,D].
        adapted = self._adapt(output.permute(0, 2, 1, 3).contiguous()).permute(0, 2, 1, 3)
        # Preserve the native stride layout as well as values: the pretrained
        # head's FP32 GEMM otherwise may select a different reduction kernel.
        restored_layout = torch.empty_strided(output.size(), output.stride(), dtype=output.dtype, device=output.device)
        return restored_layout.copy_(adapted)

    @torch.compiler.disable
    def _tirex_hook(self, module, inputs):
        if not self.adapter_enabled:
            return None
        hidden = inputs[0]
        batch, variables = self._batch_shape
        if hidden.shape[0] != batch * variables:
            raise RuntimeError("TiRex groups must preserve complete multivariate windows")
        # Leave the native left-padding tokens untouched. Include the observed
        # context and all native masked-future tokens (not ground-truth future).
        patch = self.backbone.input_patch_size
        visible = math.ceil((self.config.lookback_len + self.backbone.future_len) / patch)
        if hidden.shape[1] < visible:
            raise RuntimeError("TiRex returned fewer tokens than the observed-context/future span")
        tail = hidden[:, -visible:].reshape(batch, variables, visible, -1)
        adapted = self._adapt(tail.permute(0, 2, 1, 3).contiguous())
        adapted = adapted.permute(0, 2, 1, 3).contiguous().reshape(batch * variables, visible, -1)
        return (torch.cat((hidden[:, :-visible], adapted), dim=1),) + inputs[1:]

    def forward(self, context):
        if context.ndim != 3 or context.shape[-1] != self.config.lookback_len:
            raise ValueError("Expected [B,N,256] histories")
        self._batch_shape = tuple(context.shape[:2])
        if self.backbone_name == "toto":
            data = {
                "target": context, "target_mask": torch.ones_like(context, dtype=torch.bool),
                "series_ids": torch.zeros(context.shape[:-1], dtype=torch.long, device=context.device),
            }
            # Remove only the API's no_grad decorator. Frozen weights and
            # non-gradient histories keep the entire pre-adapter stack frozen.
            method = type(self.backbone).forecast.__wrapped__
            result = method(self.backbone, data, horizon=self.horizon,
                            decode_block_size=None, has_missing_values=False)
            result = result.permute(1, 2, 0, 3).contiguous()
        else:
            from tirex2 import TimeseriesType
            series = [TimeseriesType(target=row, past_covariates=None, future_covariates=None)
                      for row in context]
            # _predict is the un-decorated official path, including TTA-diff,
            # scaling, tokenization and native postprocessing with gradients.
            result = torch.stack(self.backbone._predict(
                series, self.horizon, tta_diff=self.backbone.tta_diff,
                preserve_grad=True, pad_context=self.pad_context,
            ))
        expected = (*context.shape[:2], len(self.quantile_levels), self.horizon)
        if tuple(result.shape) != expected or not torch.isfinite(result).all():
            raise RuntimeError(f"Invalid quantile forecast: {result.shape}; expected {expected}")
        return result

    def forecasting_loss(self, context, target, prediction):
        # Same Chronos-2 forecast-loss convention: history instance normalization
        # with arcsinh, horizon mean, quantile sum, then mean over batch/variables.
        # Native readouts retain their own nine pretrained quantile levels.
        loc = context.mean(dim=-1, keepdim=True)
        scale = (context - loc).square().mean(dim=-1, keepdim=True).sqrt()
        scale = torch.where(scale == 0, 1e-5, scale)
        normalized_target = torch.asinh((target - loc) / scale).unsqueeze(-2)
        normalized_prediction = torch.asinh((prediction - loc.unsqueeze(-2)) / scale.unsqueeze(-2))
        error = normalized_target - normalized_prediction
        levels = prediction.new_tensor(self.quantile_levels).view(1, 1, -1, 1)
        loss = 2 * torch.abs(error * ((normalized_target <= normalized_prediction).float() - levels))
        return loss.mean(dim=-1).sum(dim=-1).mean()

    def compute_loss(self, context, target):
        # Keep the physical paper batch, including batch-coupled hash balance,
        # decorrelation and ranking normalization. CPU activation storage is an
        # execution-only memory change and preserves the FP32 loss/gradients.
        with torch.autograd.graph.save_on_cpu(pin_memory=False):
            prediction = self(context)
            forecast = self.forecasting_loss(context, target, prediction)
            auxiliary = self.spatial_encoder.auxiliary_loss
            if auxiliary is None:
                raise RuntimeError("STOTHash was not executed")
            loss = forecast + auxiliary
        return loss, {"forecast_loss": float(forecast.detach()),
                      "auxiliary_loss": float(auxiliary.detach())}

    def description(self):
        return {
            "backbone": self.backbone_name, "config": asdict(self.config),
            "native_interaction": "retained", "native_readout": "retained and frozen",
            "quantile_levels": self.quantile_levels, "pad_context": self.pad_context,
            "insertion": "after transformer" if self.backbone_name == "toto" else "before output_patch_embedding",
            "trainable_parameters": sum(p.numel() for p in self.spatial_encoder.parameters() if p.requires_grad),
            "backbone_trainable_parameters": sum(p.numel() for p in self.backbone.parameters() if p.requires_grad),
            "forecast_loss": "Chronos-style arcsinh instance-normalized pinball; mean horizon, sum native quantiles, mean BN",
            "interface_differences": ["native hidden dimension and patch size", "native nine-quantile readout",
                                      "TiRex native future buffer is retained; adapter excludes artificial left padding"],
        }
