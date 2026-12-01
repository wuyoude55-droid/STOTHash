import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn


def find_project_root() -> Path:
    """Resolve resources within this checkout, with an explicit override."""
    return Path(os.environ.get("TS_PROJECT_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()


def default_official_model_dir() -> str:
    return str(Path(os.environ.get(
        "STOTHASH_CHRONOS2_MODEL_DIR",
        find_project_root() / "chronos-2" / "models" / "amazon-chronos-2",
    )).expanduser())


def is_spatial_param_name(name: str) -> bool:
    return name.startswith("spatial_encoder.")


@dataclass
class Chronos2SpatialConfig:
    official_model_dir: str = ""
    lookback_len: int = 128
    pred_len: int = 96
    max_num_variables: int = 2048
    cross_mode: str = "none"
    num_cross_layers: int = 1
    cross_residual_scale: float = 0.1
    cross_num_heads: int = 0
    cross_intermediate_size: int = 0
    dropout: float = 0.1
    freeze_chronos2: bool = True
    chronos_group_mode: str = "independent"
    backbone_batch_size: int = 1024
    selective_ratio: float = 1.0
    selective_threshold: Optional[float] = None
    selective_top_k: int = 0
    selective_score_mode: str = "patch_max"
    transport_sinkhorn_iters: int = 5
    transport_sinkhorn_epsilon: float = 0.05
    node_bias_lambda: float = 1.0
    joint_attention_temperature: float = 1.0
    hash_code_dim: int = 128
    hash_hidden_dim: int = 0
    hash_pool_mode: str = "mean"
    hash_softsign_gamma: float = 64.0
    hash_aux_loss_weight: float = 0.0
    hash_aux_max_top: int = 0
    hash_aux_max_oth: int = 32
    hash_aux_beta: float = 1.0
    hash_aux_alpha: float = 3.0

    hidden_size: int = 0
    input_patch_size: int = 0
    input_patch_stride: int = 0
    output_patch_size: int = 0
    num_quantiles: int = 0
    median_quantile_index: int = 0

    def __post_init__(self) -> None:
        if self.cross_mode not in {"none", "full", "selective"}:
            raise ValueError("Unsupported cross_mode: {}".format(self.cross_mode))
        if self.selective_score_mode not in {
            "patch_max",
            "mean_cosine",
            "last_dot",
            "transport_sinkhorn",
            "hash_lsh",
            "hash_mlp",
        }:
            raise ValueError("Unsupported selective_score_mode: {}".format(self.selective_score_mode))
        if self.chronos_group_mode not in {"independent", "sample"}:
            raise ValueError("Unsupported chronos_group_mode: {}".format(self.chronos_group_mode))
        for name in [
            "lookback_len",
            "pred_len",
            "max_num_variables",
            "num_cross_layers",
            "backbone_batch_size",
        ]:
            if getattr(self, name) <= 0:
                raise ValueError("{} must be positive, got {}".format(name, getattr(self, name)))
        if self.cross_residual_scale < 0:
            raise ValueError("cross_residual_scale must be non-negative")
        if self.selective_ratio < 0 or self.selective_ratio > 1:
            raise ValueError("selective_ratio must be in [0, 1]")
        if self.selective_top_k < 0:
            raise ValueError("selective_top_k must be non-negative")
        if self.cross_mode == "selective" and self.selective_ratio <= 0 and self.selective_top_k <= 0:
            raise ValueError(
                "selective_ratio=0/selective_top_k=0 is not valid; use cross_mode='none' for baseline."
            )
        if self.transport_sinkhorn_iters <= 0:
            raise ValueError("transport_sinkhorn_iters must be positive")
        if self.transport_sinkhorn_epsilon <= 0:
            raise ValueError("transport_sinkhorn_epsilon must be positive")
        if self.joint_attention_temperature <= 0:
            raise ValueError("joint_attention_temperature must be positive")
        if self.hash_code_dim <= 0:
            raise ValueError("hash_code_dim must be positive")
        if self.hash_hidden_dim < 0:
            raise ValueError("hash_hidden_dim must be non-negative")
        if self.hash_pool_mode not in {"mean", "last"}:
            raise ValueError("Unsupported hash_pool_mode: {}".format(self.hash_pool_mode))
        if self.hash_softsign_gamma <= 0:
            raise ValueError("hash_softsign_gamma must be positive")
        if self.hash_aux_loss_weight < 0:
            raise ValueError("hash_aux_loss_weight must be non-negative")
        if self.hash_aux_max_top < 0 or self.hash_aux_max_oth < 0:
            raise ValueError("hash_aux_max_top/hash_aux_max_oth must be non-negative")
        if self.hash_aux_beta <= 0:
            raise ValueError("hash_aux_beta must be positive")


class PatchAwareJointSpatialLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        dropout: float,
        cross_residual_scale: float,
        mode: str,
        selective_ratio: float,
        selective_top_k: int,
        selective_threshold: Optional[float],
        selective_score_mode: str,
        transport_sinkhorn_iters: int,
        transport_sinkhorn_epsilon: float,
        node_bias_lambda: float,
        joint_attention_temperature: float,
    ) -> None:
        super().__init__()
        if mode not in {"full", "selective"}:
            raise ValueError("Unsupported joint spatial mode: {}".format(mode))
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.cross_residual_scale = float(cross_residual_scale)
        self.mode = mode
        self.selective_ratio = float(selective_ratio)
        self.selective_top_k = int(selective_top_k)
        self.selective_threshold = selective_threshold
        self.selective_score_mode = selective_score_mode
        self.transport_sinkhorn_iters = int(transport_sinkhorn_iters)
        self.transport_sinkhorn_epsilon = float(transport_sinkhorn_epsilon)
        self.node_bias_lambda = float(node_bias_lambda)
        self.joint_attention_temperature = float(joint_attention_temperature)

        self.norm1 = nn.LayerNorm(hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(intermediate_size, hidden_size),
        )

    def _compute_node_scores(self, patch_scores: torch.Tensor) -> torch.Tensor:
        mode = self.selective_score_mode
        if mode == "patch_max":
            row_score = patch_scores.amax(dim=-1).mean(dim=-1)
            col_score = patch_scores.amax(dim=-2).mean(dim=-1)
            return 0.5 * (row_score + col_score)
        if mode == "mean_cosine":
            return patch_scores.mean(dim=(-2, -1))
        if mode == "last_dot":
            return patch_scores[..., -1, -1]
        if mode == "transport_sinkhorn":
            bsz, num_vars, _, num_q_patches, num_k_patches = patch_scores.shape
            flat_scores = patch_scores.reshape(
                bsz * num_vars * num_vars,
                num_q_patches,
                num_k_patches,
            )
            log_plan = flat_scores / float(self.transport_sinkhorn_epsilon)
            log_plan = log_plan - log_plan.amax(dim=(-2, -1), keepdim=True)
            for _ in range(self.transport_sinkhorn_iters):
                log_plan = log_plan - torch.logsumexp(log_plan, dim=-1, keepdim=True)
                log_plan = log_plan - torch.logsumexp(log_plan, dim=-2, keepdim=True)
            plan = torch.exp(log_plan)
            transport_plan = plan / float(max(num_q_patches, 1))
            pair_scores = (transport_plan * flat_scores).sum(dim=(-2, -1))
            return pair_scores.reshape(bsz, num_vars, num_vars)
        raise ValueError("Unsupported selective_score_mode: {}".format(mode))

    def _build_allowed_nodes(
        self,
        node_scores: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        bsz, num_vars, _ = node_scores.shape
        available = max(num_vars - 1, 0)
        eye = torch.eye(num_vars, device=node_scores.device, dtype=torch.bool)
        if available == 0:
            allowed = eye.view(1, num_vars, num_vars).expand(bsz, num_vars, num_vars)
            counts = torch.zeros((bsz, num_vars), device=node_scores.device)
            return allowed, self._format_filter_stats(counts, available)

        if (
            self.mode != "selective"
            or (
                self.selective_top_k <= 0
                and self.selective_ratio >= 1.0
                and self.selective_threshold is None
            )
        ):
            allowed = torch.ones_like(node_scores, dtype=torch.bool)
            counts = torch.full((bsz, num_vars), float(available), device=node_scores.device)
            return allowed, self._format_filter_stats(counts, available)

        external_scores = node_scores.masked_fill(
            eye.view(1, num_vars, num_vars),
            torch.finfo(node_scores.dtype).min,
        )
        if self.selective_top_k > 0:
            top_k = min(max(1, self.selective_top_k), available)
        else:
            top_k = min(max(1, int(math.ceil(self.selective_ratio * num_vars))), available)
        top_idx = torch.topk(external_scores, k=top_k, dim=-1, sorted=False).indices
        allowed_external = torch.zeros_like(node_scores, dtype=torch.bool)
        allowed_external.scatter_(dim=-1, index=top_idx, value=True)
        allowed_external = allowed_external & (~eye.view(1, num_vars, num_vars))
        if self.selective_threshold is not None:
            allowed_external = allowed_external & (node_scores >= float(self.selective_threshold))
        counts = allowed_external.sum(dim=-1).float()
        allowed = allowed_external | eye.view(1, num_vars, num_vars)
        return allowed, self._format_filter_stats(counts, available)

    @staticmethod
    def _format_filter_stats(selected_counts: torch.Tensor, available: int) -> Dict[str, torch.Tensor]:
        available_counts = torch.full_like(selected_counts, float(available))
        selected_ratio = selected_counts / max(float(available), 1.0)
        empty = (selected_counts <= 0).float()
        return {
            "selected_count": selected_counts.detach(),
            "available_source_count": available_counts.detach(),
            "selected_ratio": selected_ratio.detach(),
            "empty": empty.detach(),
        }

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.cross_residual_scale == 0:
            bsz, _, num_vars, _ = x.shape
            counts = torch.zeros((bsz, num_vars), device=x.device)
            return x, self._format_filter_stats(counts, max(num_vars - 1, 0))

        residual = x
        z = self.norm1(x).permute(0, 2, 1, 3).contiguous()
        v = self.v_proj(z)
        patch_logits = torch.einsum("bnud,bmvd->bnmuv", z, z)
        patch_logits = patch_logits / math.sqrt(float(max(self.hidden_size, 1)))

        with torch.no_grad():
            node_scores = self._compute_node_scores(patch_logits.detach())
            allowed, filter_stats = self._build_allowed_nodes(node_scores)

        logits = patch_logits / float(self.joint_attention_temperature)
        if self.node_bias_lambda != 0:
            logits = logits + float(self.node_bias_lambda) * node_scores.view(
                node_scores.shape[0],
                node_scores.shape[1],
                node_scores.shape[2],
                1,
                1,
            )
        node_mask = ~allowed.view(allowed.shape[0], allowed.shape[1], allowed.shape[2], 1, 1)
        logits = logits.masked_fill(node_mask, -torch.inf)
        bsz, num_vars, _, num_q_patches, num_k_patches = logits.shape
        flat_logits = logits.permute(0, 1, 3, 2, 4).reshape(
            bsz,
            num_vars,
            num_q_patches,
            num_vars * num_k_patches,
        )
        attn = torch.softmax(flat_logits, dim=-1)
        attn = self.dropout(attn)
        attn = attn.reshape(
            bsz,
            num_vars,
            num_q_patches,
            num_vars,
            num_k_patches,
        ).permute(0, 1, 3, 2, 4)
        context = torch.einsum("bnmuv,bmvd->bnud", attn, v)
        context = self.out_proj(context).permute(0, 2, 1, 3).contiguous()

        x = residual + self.cross_residual_scale * self.dropout(context)
        ffn_out = self.ffn(self.norm2(x))
        x = x + self.cross_residual_scale * self.dropout(ffn_out)
        return x, filter_stats


class PatchAwareJointSpatialEncoder(nn.Module):
    """
    Future-patch joint node-patch attention.

    Input and output shape are [B, future_patches, num_variables, hidden_size].
    Top-k node retrieval and patch-level attention are computed from the same
    future forecast embeddings.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        dropout: float,
        num_layers: int,
        cross_residual_scale: float,
        mode: str,
        selective_ratio: float,
        selective_top_k: int,
        selective_threshold: Optional[float],
        selective_score_mode: str,
        transport_sinkhorn_iters: int,
        transport_sinkhorn_epsilon: float,
        node_bias_lambda: float,
        joint_attention_temperature: float,
    ) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        self.layers = nn.ModuleList(
            [
                PatchAwareJointSpatialLayer(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    intermediate_size=intermediate_size,
                    dropout=dropout,
                    cross_residual_scale=cross_residual_scale,
                    mode=mode,
                    selective_ratio=selective_ratio,
                    selective_top_k=selective_top_k,
                    selective_threshold=selective_threshold,
                    selective_score_mode=selective_score_mode,
                    transport_sinkhorn_iters=transport_sinkhorn_iters,
                    transport_sinkhorn_epsilon=transport_sinkhorn_epsilon,
                    node_bias_lambda=node_bias_lambda,
                    joint_attention_temperature=joint_attention_temperature,
                )
                for _ in range(int(num_layers))
            ]
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        stats = None
        for layer in self.layers:
            x, stats = layer(x)
        return x, stats


class Chronos2SpatialModel(nn.Module):
    def __init__(self, config: Chronos2SpatialConfig) -> None:
        super().__init__()
        self.config = config
        self.chronos2 = self._load_chronos2(config.official_model_dir)

        chronos_cfg = self.chronos2.chronos_config
        self.hidden_size = int(self.chronos2.model_dim)
        self.input_patch_size = int(chronos_cfg.input_patch_size)
        self.input_patch_stride = int(chronos_cfg.input_patch_stride)
        self.output_patch_size = int(chronos_cfg.output_patch_size)
        self.num_quantiles = int(self.chronos2.num_quantiles)
        quantiles = self.chronos2.quantiles.detach().float().cpu()
        self.median_quantile_index = int(torch.argmin(torch.abs(quantiles - 0.5)).item())
        self.reg_token_count = 1 if bool(chronos_cfg.use_reg_token) else 0

        self.cross_num_heads = int(config.cross_num_heads or self.chronos2.config.num_heads)
        self.cross_intermediate_size = int(config.cross_intermediate_size or self.chronos2.config.d_ff)
        self.num_output_patches = int(math.ceil(config.pred_len / self.output_patch_size))
        if self.num_output_patches > int(chronos_cfg.max_output_patches):
            raise ValueError(
                "pred_len={} requires num_output_patches={}, exceeding Chronos-2 max_output_patches={}".format(
                    config.pred_len,
                    self.num_output_patches,
                    chronos_cfg.max_output_patches,
                )
            )

        self.config.official_model_dir = config.official_model_dir or default_official_model_dir()
        self.config.hidden_size = self.hidden_size
        self.config.input_patch_size = self.input_patch_size
        self.config.input_patch_stride = self.input_patch_stride
        self.config.output_patch_size = self.output_patch_size
        self.config.num_quantiles = self.num_quantiles
        self.config.median_quantile_index = self.median_quantile_index

        self.spatial_encoder = None
        if config.cross_mode != "none":
            self.spatial_encoder = PatchAwareJointSpatialEncoder(
                hidden_size=self.hidden_size,
                num_heads=self.cross_num_heads,
                intermediate_size=self.cross_intermediate_size,
                dropout=config.dropout,
                num_layers=config.num_cross_layers,
                cross_residual_scale=config.cross_residual_scale,
                mode=config.cross_mode,
                selective_ratio=config.selective_ratio,
                selective_top_k=config.selective_top_k,
                selective_threshold=config.selective_threshold,
                selective_score_mode=config.selective_score_mode,
                transport_sinkhorn_iters=config.transport_sinkhorn_iters,
                transport_sinkhorn_epsilon=config.transport_sinkhorn_epsilon,
                node_bias_lambda=config.node_bias_lambda,
                joint_attention_temperature=config.joint_attention_temperature,
            )

        self._last_filter_stats = None
        self._last_loss_breakdown = None
        self._last_timing = None
        self._timing_enabled = False
        self._apply_freeze_policy()

    @staticmethod
    def _load_chronos2(model_dir: str):
        try:
            from chronos.chronos2 import Chronos2Model
        except Exception as exc:
            raise ImportError(
                "Chronos-2 requires the official chronos package. Install with "
                "`pip install \"chronos-forecasting>=2.0\"` in the active environment."
            ) from exc

        return Chronos2Model.from_pretrained(model_dir or default_official_model_dir())

    def _apply_freeze_policy(self) -> None:
        for param in self.chronos2.parameters():
            param.requires_grad = not self.config.freeze_chronos2
        if self.config.freeze_chronos2:
            self.chronos2.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.config.freeze_chronos2:
            self.chronos2.eval()
        return self

    def adapter_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            name: tensor
            for name, tensor in self.state_dict().items()
            if not name.startswith("chronos2.")
        }

    def load_adapter_state_dict(self, state_dict: Dict[str, torch.Tensor], strict: bool = True):
        incompatible = self.load_state_dict(state_dict, strict=False)
        missing = [
            name
            for name in incompatible.missing_keys
            if not name.startswith("chronos2.") and name not in state_dict
        ]
        unexpected = list(incompatible.unexpected_keys)
        missing_official = [
            name for name in incompatible.missing_keys if name.startswith("chronos2.")
        ]
        if strict and (missing or unexpected):
            raise RuntimeError(
                "Adapter state mismatch. missing={} unexpected={}".format(missing, unexpected)
            )
        return {
            "missing_adapter": missing,
            "unexpected": unexpected,
            "missing_official_ignored_count": len(missing_official),
            "missing_official_ignored_head": missing_official[:20],
        }

    def semantics(self) -> Dict[str, object]:
        return {
            "temporal_backbone": "official_chronos2_pretrained",
            "input_shape": "[B, N, L]",
            "temporal_reshape": "[B*N, L]",
            "chronos2_group_mode": self.config.chronos_group_mode,
            "chronos2_group_learning": (
                "disabled; group_ids omitted so Chronos-2 assigns unique group ids"
                if self.config.chronos_group_mode == "independent"
                else "enabled; each sample window's variables share a group id, different windows are separate groups"
            ),
            "token_layout": "context_patches + REG + future_patches",
            "future_patch_input": "time_encoding_only; no future covariate values are provided",
            "temporal_output": "[B*N, context_patches + REG + future_patches, D]",
            "spatial_retrieval_input": "future_forecast_patches_only",
            "spatial_apply_tokens": "future_patches_only",
            "spatial_attention": "direct raw future-patch similarity + node-biased joint patch attention",
            "forecast_head": "official_chronos2_output_patch_embedding on forecast_embeds",
            "spatial_enabled": self.config.cross_mode != "none",
            "cross_mode": self.config.cross_mode,
            "sample_level_or_block_level": "future node-patch joint attention over top-k nodes",
            "metric_scope": "all_variables_avg",
            "selective_top_k": self.config.selective_top_k,
            "selective_ratio": self.config.selective_ratio,
            "selective_score_mode": self.config.selective_score_mode,
            "transport_similarity": (
                "future_patch_raw_dot_product"
                if self.config.selective_score_mode == "transport_sinkhorn"
                else ""
            ),
            "transport_sinkhorn_iters": self.config.transport_sinkhorn_iters,
            "transport_sinkhorn_epsilon": self.config.transport_sinkhorn_epsilon,
            "node_bias_lambda": self.config.node_bias_lambda,
            "joint_attention_temperature": self.config.joint_attention_temperature,
            "future_patch_source": "Chronos-2 generated forecast embeddings from future time encoding",
            "official_chronos2_frozen": self.config.freeze_chronos2,
        }

    def set_timing_enabled(self, enabled: bool) -> None:
        self._timing_enabled = bool(enabled)
        self._last_timing = None

    def _sync_if_cuda(self) -> None:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass

    def _timer_start(self) -> Optional[float]:
        if not self._timing_enabled:
            return None
        self._sync_if_cuda()
        return time.perf_counter()

    def _timer_stop(self, name: str, start: Optional[float]) -> None:
        if start is None:
            return
        self._sync_if_cuda()
        elapsed = time.perf_counter() - start
        if self._last_timing is None:
            self._last_timing = {}
        self._last_timing[name] = float(self._last_timing.get(name, 0.0) + elapsed)

    def _reset_timing(self) -> None:
        if self._timing_enabled:
            self._last_timing = {
                "temporal_encode_seconds": 0.0,
                "transport_seconds": 0.0,
                "spatial_seconds": 0.0,
                "decode_seconds": 0.0,
            }

    def _run_chronos2_encode(
        self,
        flat_context: torch.Tensor,
        batch_size: int,
        num_vars: int,
    ):
        outputs = []
        locs = []
        scales = []
        future_masks = []
        num_context_patches = None
        chunk_size = int(self.config.backbone_batch_size)
        grad_enabled = torch.is_grad_enabled() and not self.config.freeze_chronos2
        with torch.set_grad_enabled(grad_enabled):
            if self.config.chronos_group_mode == "sample":
                samples_per_chunk = max(1, chunk_size // max(int(num_vars), 1))
                sample_ranges = [
                    (
                        sample_start * num_vars,
                        min(batch_size, sample_start + samples_per_chunk) * num_vars,
                    )
                    for sample_start in range(0, batch_size, samples_per_chunk)
                ]
            else:
                sample_ranges = [
                    (start, min(start + chunk_size, flat_context.shape[0]))
                    for start in range(0, flat_context.shape[0], chunk_size)
                ]

            for start, end in sample_ranges:
                context_chunk = flat_context[start:end]
                group_ids = None
                if self.config.chronos_group_mode == "sample":
                    if context_chunk.shape[0] % num_vars != 0:
                        raise RuntimeError("Grouped Chronos-2 chunks must contain whole sample windows.")
                    chunk_samples = context_chunk.shape[0] // num_vars
                    group_ids = torch.arange(
                        chunk_samples,
                        dtype=torch.long,
                        device=context_chunk.device,
                    ).repeat_interleave(num_vars)
                encoder_outputs, loc_scale, patched_future_mask, n_context = self.chronos2.encode(
                    context=context_chunk,
                    context_mask=None,
                    group_ids=group_ids,
                    future_covariates=None,
                    future_covariates_mask=None,
                    num_output_patches=self.num_output_patches,
                    future_target=None,
                    future_target_mask=None,
                    output_attentions=False,
                )
                hidden = encoder_outputs[0]
                outputs.append(hidden)
                loc, scale = loc_scale
                locs.append(loc)
                scales.append(scale)
                future_masks.append(patched_future_mask)
                if num_context_patches is None:
                    num_context_patches = int(n_context)
                elif num_context_patches != int(n_context):
                    raise RuntimeError("Chronos-2 returned inconsistent context patch counts.")
        loc_scale = (torch.cat(locs, dim=0), torch.cat(scales, dim=0))
        return torch.cat(outputs, dim=0), loc_scale, torch.cat(future_masks, dim=0), int(num_context_patches)

    def _build_spatial_forecast_embeds(
        self,
        hidden_states: torch.Tensor,
        batch_size: int,
        num_vars: int,
        num_context_patches: int,
    ) -> torch.Tensor:
        total_tokens = hidden_states.shape[1]
        expected_tokens = num_context_patches + self.reg_token_count + self.num_output_patches
        if total_tokens != expected_tokens:
            raise RuntimeError(
                "Unexpected Chronos-2 token count: got {}, expected {}".format(
                    total_tokens,
                    expected_tokens,
                )
            )

        all_tokens = hidden_states.reshape(batch_size, num_vars, total_tokens, self.hidden_size)
        all_tokens = all_tokens.permute(0, 2, 1, 3).contiguous()
        future_start = total_tokens - self.num_output_patches
        future_tokens = all_tokens[:, future_start:, :, :]
        if self.spatial_encoder is None:
            self._last_filter_stats = None
            return future_tokens.permute(0, 2, 1, 3).contiguous().reshape(
                batch_size * num_vars,
                self.num_output_patches,
                self.hidden_size,
            )

        hidden = future_tokens.shape[-1]
        spatial_timer = self._timer_start()
        spatial_out, filter_stats = self.spatial_encoder(future_tokens)
        self._timer_stop("spatial_seconds", spatial_timer)
        self._last_filter_stats = filter_stats
        return spatial_out.permute(0, 2, 1, 3).contiguous().reshape(
            batch_size * num_vars,
            self.num_output_patches,
            hidden,
        )

    def encode_forecast_embeds(self, x: torch.Tensor, y: Optional[torch.Tensor] = None):
        self._reset_timing()
        if x.ndim != 3:
            raise ValueError("Expected [B, N, L], got {}".format(tuple(x.shape)))
        bsz, num_vars, lookback_len = x.shape
        if lookback_len != self.config.lookback_len:
            raise ValueError("Expected lookback_len={}, got {}".format(self.config.lookback_len, lookback_len))
        if num_vars > self.config.max_num_variables:
            raise ValueError("num_variables exceeds max_num_variables")
        flat_x = x.reshape(bsz * num_vars, lookback_len)
        if y is not None:
            if y.ndim != 3:
                raise ValueError("Expected target [B, N, P], got {}".format(tuple(y.shape)))
            if y.shape[:2] != (bsz, num_vars) or y.shape[-1] != self.config.pred_len:
                raise ValueError("Target shape does not match x/pred_len: {}".format(tuple(y.shape)))
        encode_timer = self._timer_start()
        hidden, loc_scale, future_mask, num_context_patches = self._run_chronos2_encode(
            flat_x,
            bsz,
            num_vars,
        )
        self._timer_stop("temporal_encode_seconds", encode_timer)
        forecast_embeds = self._build_spatial_forecast_embeds(hidden, bsz, num_vars, num_context_patches)
        return forecast_embeds, loc_scale, future_mask, num_context_patches

    def _decode_quantiles(
        self,
        forecast_embeds: torch.Tensor,
        loc_scale,
        patched_future_covariates_mask: torch.Tensor,
        future_target: Optional[torch.Tensor] = None,
        return_predictions: bool = True,
    ):
        batch_size = forecast_embeds.shape[0]
        if forecast_embeds.shape[1] != self.num_output_patches:
            raise RuntimeError(
                "Expected forecast_embeds with {} patches, got {}".format(
                    self.num_output_patches,
                    forecast_embeds.shape[1],
                )
            )
        decode_timer = self._timer_start()
        quantile_preds = self.chronos2.output_patch_embedding(forecast_embeds)
        quantile_preds = quantile_preds.reshape(
            batch_size,
            self.num_output_patches,
            self.num_quantiles,
            self.output_patch_size,
        )
        quantile_preds = quantile_preds.permute(0, 2, 1, 3).contiguous().reshape(
            batch_size,
            self.num_quantiles,
            self.num_output_patches * self.output_patch_size,
        )

        loss = None
        if future_target is not None:
            loss = self.chronos2._compute_loss(
                quantile_preds=quantile_preds,
                future_target=future_target,
                future_target_mask=None,
                patched_future_covariates_mask=patched_future_covariates_mask,
                loc_scale=loc_scale,
                num_output_patches=self.num_output_patches,
            )

        if not return_predictions:
            self._timer_stop("decode_seconds", decode_timer)
            return None, loss

        flat = quantile_preds.reshape(
            batch_size,
            self.num_quantiles * self.num_output_patches * self.output_patch_size,
        )
        flat = self.chronos2.instance_norm.inverse(flat, loc_scale)
        quantile_preds = flat.reshape(
            batch_size,
            self.num_quantiles,
            self.num_output_patches * self.output_patch_size,
        )
        self._timer_stop("decode_seconds", decode_timer)
        return quantile_preds, loss

    def compute_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        forecast_embeds, loc_scale, future_mask, _ = self.encode_forecast_embeds(x, y)
        flat_y = y.reshape(y.shape[0] * y.shape[1], y.shape[2])
        _, forecast_loss = self._decode_quantiles(
            forecast_embeds,
            loc_scale,
            future_mask,
            flat_y,
            return_predictions=False,
        )
        if forecast_loss is None:
            raise RuntimeError("Chronos-2 loss was not computed.")
        self._last_loss_breakdown = {
            "forecast_loss": forecast_loss.detach(),
            "total_loss": forecast_loss.detach(),
        }
        return forecast_loss

    @torch.no_grad()
    def predict_quantiles(self, x: torch.Tensor) -> torch.Tensor:
        forecast_embeds, loc_scale, future_mask, _ = self.encode_forecast_embeds(x, None)
        quantiles, _ = self._decode_quantiles(forecast_embeds, loc_scale, future_mask, None)
        bsz, num_vars, _ = x.shape
        quantiles = quantiles[:, :, : self.config.pred_len]
        return quantiles.reshape(bsz, num_vars, self.num_quantiles, self.config.pred_len)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, reduce: str = "median") -> torch.Tensor:
        quantiles = self.predict_quantiles(x)
        if reduce == "none":
            return quantiles
        if reduce == "median":
            return quantiles[:, :, self.median_quantile_index, :]
        if reduce == "mean":
            return quantiles.mean(dim=2)
        raise ValueError("Unsupported reduce mode: {}".format(reduce))

    def get_last_filter_stats(self) -> Optional[Dict[str, torch.Tensor]]:
        return self._last_filter_stats

    def get_last_loss_breakdown(self) -> Optional[Dict[str, torch.Tensor]]:
        return self._last_loss_breakdown

    def get_last_timing(self) -> Optional[Dict[str, float]]:
        if self._last_timing is None:
            return None
        return dict(self._last_timing)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.predict(x, reduce="median")
