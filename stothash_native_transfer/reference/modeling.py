import importlib.util
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


_THIS_DIR = Path(__file__).resolve().parent
_BASE_MODELING_PATH = _THIS_DIR / "base_modeling.py"
_BASE_SPEC = importlib.util.spec_from_file_location(
    "_chronos_spatial_v3_base_modeling",
    _BASE_MODELING_PATH,
)
if _BASE_SPEC is None or _BASE_SPEC.loader is None:
    raise ImportError("Unable to load Chronos Spatial V3 base modeling module")
_BASE = importlib.util.module_from_spec(_BASE_SPEC)
sys.modules[_BASE_SPEC.name] = _BASE
_BASE_SPEC.loader.exec_module(_BASE)

default_official_model_dir = _BASE.default_official_model_dir
find_project_root = _BASE.find_project_root


def is_spatial_param_name(name: str) -> bool:
    return name.startswith("spatial_encoder.")


@dataclass
class Chronos2SpatialConfig(_BASE.Chronos2SpatialConfig):
    relation_teacher: str = "ot"
    code_style: str = "hash"
    eval_code_mode: str = "binary"
    residual_mode: str = "fixed"
    teacher_seed: int = 2024
    routing_mode: str = "hash"
    hash_top_k: int = 4
    hash_softsign_gamma: float = 64.0
    hash_gate_lambda: float = 0.25
    hash_position_limit: int = 64
    ot_pairs_per_sample: int = 16
    ot_similarity_scale: float = 0.5
    ot_loss_weight: float = 0.1
    ot_rank_loss_weight: float = 0.01
    ot_rank_margin: float = 0.1
    hash_balance_loss_weight: float = 0.01
    hash_quantization_loss_weight: float = 0.01
    hash_decorrelation_loss_weight: float = 0.001
    hash_routing_noise_start: float = 0.0
    hash_routing_noise_end: float = 0.0
    hash_routing_noise_decay_steps: int = 1
    hash_random_neighbors_start: int = 0
    hash_random_neighbors_decay_steps: int = 1
    hash_st_binary_start_step: int = 0
    spatial_neighbor_chunk_size: int = 32
    direct_ot_query_chunk_size: int = 256
    direct_ot_candidate_chunk_size: int = 32
    attention_epsilon: float = 1e-6

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.relation_teacher not in {"ot", "cosine", "correlation", "none"}:
            raise ValueError("Unknown relation_teacher")
        if self.code_style not in {"hash", "continuous"}:
            raise ValueError("Unknown code_style")
        if self.eval_code_mode not in {"continuous", "binary"}:
            raise ValueError("Unknown eval_code_mode")
        if self.residual_mode not in {"fixed", "zero_init"}:
            raise ValueError("Unknown residual_mode")
        if self.cross_mode == "full":
            raise ValueError("V3 supports cross_mode='selective' or 'none', not 'full'")
        if self.routing_mode not in {"hash", "dense", "direct_ot"}:
            raise ValueError(
                "Unsupported routing_mode: {}. Expected hash, dense, or direct_ot".format(
                    self.routing_mode
                )
            )
        for name in [
            "hash_top_k",
            "hash_position_limit",
            "ot_pairs_per_sample",
            "hash_routing_noise_decay_steps",
            "hash_random_neighbors_decay_steps",
            "spatial_neighbor_chunk_size",
            "direct_ot_query_chunk_size",
            "direct_ot_candidate_chunk_size",
        ]:
            if getattr(self, name) <= 0:
                raise ValueError("{} must be positive".format(name))
        for name in ["hash_random_neighbors_start", "hash_st_binary_start_step"]:
            if getattr(self, name) < 0:
                raise ValueError("{} must be non-negative".format(name))
        for name in [
            "ot_similarity_scale",
            "attention_epsilon",
        ]:
            if getattr(self, name) <= 0:
                raise ValueError("{} must be positive".format(name))
        for name in [
            "hash_gate_lambda",
            "ot_loss_weight",
            "ot_rank_loss_weight",
            "ot_rank_margin",
            "hash_balance_loss_weight",
            "hash_quantization_loss_weight",
            "hash_decorrelation_loss_weight",
            "hash_routing_noise_start",
            "hash_routing_noise_end",
        ]:
            if getattr(self, name) < 0:
                raise ValueError("{} must be non-negative".format(name))


class TemporalHashEncoder(nn.Module):
    """Order-aware node signature and continuous/binary hash codes."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        code_dim: int,
        max_patches: int,
        softsign_gamma: float,
        code_style: str = "hash",
    ) -> None:
        super().__init__()
        self.max_patches = int(max_patches)
        self.softsign_gamma = float(softsign_gamma)
        self.code_style = code_style
        self.patch_projection = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
        )
        self.position_embedding = nn.Parameter(torch.empty(max_patches, hidden_dim))
        self.temporal_weight1 = nn.Parameter(torch.empty(max_patches, max_patches))
        self.temporal_bias1 = nn.Parameter(torch.zeros(max_patches))
        self.temporal_weight2 = nn.Parameter(torch.empty(max_patches, max_patches))
        self.temporal_bias2 = nn.Parameter(torch.zeros(max_patches))
        self.pool_score = nn.Linear(hidden_dim, 1)
        self.hash_projection = nn.Linear(hidden_dim, code_dim)
        nn.init.normal_(self.position_embedding, std=0.02)
        nn.init.xavier_uniform_(self.temporal_weight1)
        nn.init.xavier_uniform_(self.temporal_weight2)

    def forward(self, patches: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if patches.ndim != 4:
            raise ValueError("Expected [B, N, P, D], got {}".format(tuple(patches.shape)))
        num_patches = patches.shape[2]
        if num_patches > self.max_patches:
            raise ValueError(
                "num_patches={} exceeds hash_position_limit={}".format(
                    num_patches,
                    self.max_patches,
                )
            )
        z = self.patch_projection(patches)
        z = z + self.position_embedding[:num_patches].view(1, 1, num_patches, -1)
        temporal_input = z.transpose(-2, -1)
        mixed = F.linear(
            temporal_input,
            self.temporal_weight1[:num_patches, :num_patches],
            self.temporal_bias1[:num_patches],
        )
        mixed = F.gelu(mixed)
        mixed = F.linear(
            mixed,
            self.temporal_weight2[:num_patches, :num_patches],
            self.temporal_bias2[:num_patches],
        ).transpose(-2, -1)
        mixed = F.gelu(mixed + z)
        pool_weights = torch.softmax(self.pool_score(mixed).squeeze(-1), dim=-1)
        signature = torch.sum(pool_weights.unsqueeze(-1) * mixed, dim=-2)
        hash_logits = self.hash_projection(signature)
        continuous_code = (
            hash_logits if self.code_style == "continuous"
            else F.softsign(self.softsign_gamma * hash_logits)
        )
        hard_code = torch.where(
            hash_logits >= 0,
            torch.ones_like(hash_logits),
            -torch.ones_like(hash_logits),
        )
        return signature, continuous_code, hard_code


class HashRoutedPatchSpatialLayer(nn.Module):
    """OT-supervised Hash Top-K followed by selected-neighbor patch attention."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dropout: float,
        cross_residual_scale: float,
        config: Chronos2SpatialConfig,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.cross_residual_scale = float(cross_residual_scale)
        self.config = config
        self.norm1 = nn.LayerNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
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
        self.register_buffer(
            "routing_train_step",
            torch.zeros((), dtype=torch.long),
        )
        self.register_buffer("teacher_step", torch.zeros((), dtype=torch.long))
        self.residual_gate = nn.Parameter(
            torch.zeros(()), requires_grad=config.residual_mode == "zero_init"
        )
        # Construct shared OTSA modules before the hash encoder.  With the same
        # random seed, Dense OTSA, Full STOTHash, and Direct-OT oracle therefore
        # start from identical attention/FFN parameters; only routing differs.
        self.hash_encoder: Optional[TemporalHashEncoder]
        if config.routing_mode == "hash":
            hash_hidden_dim = int(
                config.hash_hidden_dim or min(max(hidden_size // 2, 64), 256)
            )
            self.hash_encoder = TemporalHashEncoder(
                input_dim=hidden_size,
                hidden_dim=hash_hidden_dim,
                code_dim=int(config.hash_code_dim),
                max_patches=int(config.hash_position_limit),
                softsign_gamma=float(config.hash_softsign_gamma),
                code_style=config.code_style,
            )
        else:
            self.hash_encoder = None
        self.auxiliary_loss: Optional[torch.Tensor] = None
        self.loss_breakdown: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _gather_nodes(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        batch_size, num_vars, candidate_count = indices.shape
        batch_indices = torch.arange(values.shape[0], device=values.device).view(-1, 1, 1)
        batch_indices = batch_indices.expand(batch_size, num_vars, candidate_count)
        return values[batch_indices, indices]

    @staticmethod
    def _sinkhorn_distance(
        cost: torch.Tensor,
        epsilon: float,
        iterations: int,
    ) -> torch.Tensor:
        if cost.ndim != 3:
            raise ValueError("Expected Sinkhorn cost [M, P, P]")
        num_rows, num_cols = cost.shape[-2:]
        log_kernel = -cost / float(epsilon)
        log_a = cost.new_full((cost.shape[0], num_rows), -math.log(max(num_rows, 1)))
        log_b = cost.new_full((cost.shape[0], num_cols), -math.log(max(num_cols, 1)))
        log_u = torch.zeros_like(log_a)
        log_v = torch.zeros_like(log_b)
        for _ in range(int(iterations)):
            log_u = log_a - torch.logsumexp(log_kernel + log_v.unsqueeze(-2), dim=-1)
            log_v = log_b - torch.logsumexp(log_kernel + log_u.unsqueeze(-1), dim=-2)
        log_plan = log_kernel + log_u.unsqueeze(-1) + log_v.unsqueeze(-2)
        plan = torch.exp(log_plan)
        return torch.sum(plan * cost, dim=(-2, -1))

    @staticmethod
    def _ot_neighbor_ranking_loss(
        predicted_a: torch.Tensor,
        predicted_b: torch.Tensor,
        target_a: torch.Tensor,
        target_b: torch.Tensor,
        margin: float,
    ) -> torch.Tensor:
        a_is_positive = target_a >= target_b
        positive = torch.where(a_is_positive, predicted_a, predicted_b)
        negative = torch.where(a_is_positive, predicted_b, predicted_a)
        target_gap = (target_a - target_b).abs().detach()
        per_pair = F.relu(float(margin) - positive + negative)
        weighted_sum = torch.sum(target_gap * per_pair)
        return weighted_sum / target_gap.sum().clamp_min(1e-6)

    def _sampled_ot_hash_losses(
        self,
        patches: torch.Tensor,
        continuous_code: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_vars, _, _ = patches.shape
        if num_vars < 2:
            zero = continuous_code.sum() * 0.0
            return zero, zero
        pair_count = int(self.config.ot_pairs_per_sample)
        generator = torch.Generator(device=patches.device)
        generator.manual_seed(int(self.config.teacher_seed) + int(self.teacher_step.item()))
        self.teacher_step.add_(1)
        anchor = torch.randint(num_vars, (batch_size, pair_count), device=patches.device, generator=generator)
        offset_a = torch.randint(1, num_vars, (batch_size, pair_count), device=patches.device, generator=generator)
        candidate_a = (anchor + offset_a) % num_vars
        if num_vars > 2:
            offset_delta = torch.randint(1, num_vars - 1, (batch_size, pair_count), device=patches.device, generator=generator)
            offset_b = ((offset_a - 1 + offset_delta) % (num_vars - 1)) + 1
            candidate_b = (anchor + offset_b) % num_vars
        else:
            candidate_b = None
        batch_index = torch.arange(batch_size, device=patches.device).view(-1, 1)
        batch_index = batch_index.expand(batch_size, pair_count)
        if self.config.relation_teacher == "none" or self.config.ot_loss_weight == 0:
            zero = continuous_code.sum() * 0.0
            return zero, zero
        detached_patches = patches.detach()
        with torch.no_grad():
            anchor_patches = F.normalize(
                detached_patches[batch_index, anchor],
                dim=-1,
            )

        def pair_similarity(candidate: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            with torch.no_grad():
                candidate_patches = F.normalize(
                    detached_patches[batch_index, candidate],
                    dim=-1,
                )
                if self.config.relation_teacher == "ot":
                    cost = 1.0 - torch.einsum("bmpd,bmqd->bmpq", anchor_patches, candidate_patches)
                    flat_cost = cost.reshape(-1, cost.shape[-2], cost.shape[-1])
                    distance = self._sinkhorn_distance(
                        flat_cost,
                        epsilon=float(self.config.transport_sinkhorn_epsilon),
                        iterations=int(self.config.transport_sinkhorn_iters),
                    ).reshape(batch_size, pair_count)
                    target = torch.exp(-distance / float(self.config.ot_similarity_scale))
                else:
                    a = detached_patches[batch_index, anchor].flatten(-2)
                    b = detached_patches[batch_index, candidate].flatten(-2)
                    if self.config.relation_teacher == "correlation":
                        a = a - a.mean(dim=-1, keepdim=True)
                        b = b - b.mean(dim=-1, keepdim=True)
                    target = 0.5 * (F.cosine_similarity(a, b, dim=-1, eps=1e-8) + 1.0)
                    target = target.clamp(0.0, 1.0)
            anchor_code = continuous_code[batch_index, anchor]
            candidate_code = continuous_code[batch_index, candidate]
            predicted = 0.5 * (
                F.cosine_similarity(anchor_code, candidate_code, dim=-1) + 1.0
            )
            return predicted, target

        predicted_a, target_a = pair_similarity(candidate_a)
        if candidate_b is None:
            metric_loss = F.mse_loss(predicted_a, target_a)
            return metric_loss, continuous_code.sum() * 0.0

        predicted_b, target_b = pair_similarity(candidate_b)
        metric_loss = 0.5 * (
            F.mse_loss(predicted_a, target_a) + F.mse_loss(predicted_b, target_b)
        )
        ranking_loss = self._ot_neighbor_ranking_loss(
            predicted_a,
            predicted_b,
            target_a,
            target_b,
            margin=float(self.config.ot_rank_margin),
        )
        return metric_loss, ranking_loss

    def _hash_regularization(
        self,
        continuous_code: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_code = continuous_code.reshape(-1, continuous_code.shape[-1])
        balance = flat_code.mean(dim=0).square().mean()
        quantization = (1.0 - flat_code.abs()).square().mean()
        if flat_code.shape[0] <= 1 or flat_code.shape[1] <= 1:
            decorrelation = flat_code.sum() * 0.0
        else:
            normalized = flat_code - flat_code.mean(dim=0, keepdim=True)
            gram = normalized.transpose(0, 1) @ normalized / float(flat_code.shape[0])
            off_diagonal = gram - torch.diag_embed(torch.diagonal(gram))
            decorrelation = off_diagonal.square().mean()
        return balance, quantization, decorrelation

    @staticmethod
    def _pairwise_similarity(code: torch.Tensor) -> torch.Tensor:
        normalized = F.normalize(code, dim=-1)
        return 0.5 * (torch.einsum("bnl,bml->bnm", normalized, normalized) + 1.0)

    def _select_hash_neighbors(
        self,
        continuous_code: torch.Tensor,
        hard_code: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, float, int, int, bool]:
        _, num_vars, _ = continuous_code.shape
        top_k = min(int(self.config.hash_top_k), num_vars - 1)
        random_count = min(self._scheduled_random_neighbor_count(), top_k)
        hash_count = top_k - random_count
        eye = torch.eye(num_vars, device=continuous_code.device, dtype=torch.bool).view(
            1,
            num_vars,
            num_vars,
        )
        st_binary_active = (
            self.training
            and int(self.config.hash_st_binary_start_step) > 0
            and int(self.routing_train_step.item())
            >= int(self.config.hash_st_binary_start_step)
        )
        if self.training and st_binary_active:
            routing_code = continuous_code + (hard_code - continuous_code).detach()
            routing_similarity = self._pairwise_similarity(routing_code)
        elif self.training:
            routing_similarity = self._pairwise_similarity(continuous_code)
        else:
            use_continuous = (
                self.config.code_style == "continuous"
                or self.config.eval_code_mode == "continuous"
            )
            routing_similarity = self._pairwise_similarity(continuous_code if use_continuous else hard_code)
        # Self-similarity is never selected or reported. Masking in place
        # avoids retaining a second dense [B, N, N] matrix while preserving
        # the selected values and their gradients exactly.
        routing_similarity.masked_fill_(eye, -torch.inf)
        noise_scale = self._routing_noise_scale()
        selection_similarity = routing_similarity
        if self.training and noise_scale > 0.0:
            uniform = torch.rand_like(routing_similarity).clamp_(
                min=float(self.config.attention_epsilon),
                max=1.0 - float(self.config.attention_epsilon),
            )
            gumbel_noise = -torch.log(-torch.log(uniform))
            selection_similarity = routing_similarity + noise_scale * gumbel_noise
        hash_indices = torch.topk(
            selection_similarity,
            k=hash_count,
            dim=-1,
            sorted=False,
        ).indices
        if random_count > 0:
            blocked = eye.expand(continuous_code.shape[0], -1, -1).clone()
            if hash_count > 0:
                blocked.scatter_(dim=-1, index=hash_indices, value=True)
            random_scores = torch.rand_like(routing_similarity).masked_fill(
                blocked,
                -torch.inf,
            )
            random_indices = torch.topk(
                random_scores,
                k=random_count,
                dim=-1,
                sorted=False,
            ).indices
            neighbor_indices = torch.cat([hash_indices, random_indices], dim=-1)
        else:
            neighbor_indices = hash_indices
        neighbor_indices = neighbor_indices.detach()

        selected_similarity = torch.gather(
            routing_similarity,
            dim=-1,
            index=neighbor_indices,
        )
        if self.training:
            self.routing_train_step.add_(1)
        return (
            neighbor_indices,
            selected_similarity,
            noise_scale,
            random_count,
            top_k,
            st_binary_active,
        )

    @staticmethod
    def _all_neighbor_indices(
        batch_size: int,
        num_vars: int,
        device: torch.device,
    ) -> torch.Tensor:
        candidates = torch.arange(num_vars, device=device).expand(num_vars, -1)
        nonself = ~torch.eye(num_vars, device=device, dtype=torch.bool)
        indices = candidates[nonself].reshape(num_vars, num_vars - 1)
        return indices.unsqueeze(0).expand(batch_size, -1, -1)

    def _select_direct_ot_neighbors(
        self,
        patches: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Use exact OT affinities for Top-K retrieval without hash codes."""
        batch_size, num_vars, _, _ = patches.shape
        candidate_indices = self._all_neighbor_indices(
            batch_size=batch_size,
            num_vars=num_vars,
            device=patches.device,
        )
        top_k = min(int(self.config.hash_top_k), num_vars - 1)
        affinities = patches.new_empty((batch_size, num_vars, num_vars - 1))
        query_chunk_size = int(self.config.direct_ot_query_chunk_size)
        candidate_chunk_size = int(self.config.direct_ot_candidate_chunk_size)
        with torch.no_grad():
            normalized = F.normalize(patches.detach(), dim=-1)
            for query_start in range(0, num_vars, query_chunk_size):
                query_end = min(query_start + query_chunk_size, num_vars)
                query = normalized[:, query_start:query_end]
                candidates = candidate_indices[0, query_start:query_end]
                for start in range(0, num_vars - 1, candidate_chunk_size):
                    end = min(start + candidate_chunk_size, num_vars - 1)
                    candidate = normalized[:, candidates[:, start:end]]
                    cost = 1.0 - torch.einsum("bqpd,bqcrd->bqcpr", query, candidate)
                    distance = self._sinkhorn_distance(
                        cost.reshape(-1, cost.shape[-2], cost.shape[-1]),
                        epsilon=float(self.config.transport_sinkhorn_epsilon),
                        iterations=int(self.config.transport_sinkhorn_iters),
                    ).reshape(batch_size, query_end - query_start, end - start)
                    affinities[:, query_start:query_end, start:end] = torch.exp(
                        -distance / float(self.config.ot_similarity_scale)
                    )
        selected_similarity, positions = torch.topk(
            affinities,
            k=top_k,
            dim=-1,
            sorted=False,
        )
        return torch.gather(candidate_indices, -1, positions), selected_similarity

    @staticmethod
    def _annealed_integer(start: int, end: int, step: int, decay_steps: int) -> int:
        progress = min(float(step) / float(max(decay_steps, 1)), 1.0)
        return int(round(float(start) + progress * float(end - start)))

    def _scheduled_random_neighbor_count(self) -> int:
        if not self.training:
            return 0
        return max(
            self._annealed_integer(
                int(self.config.hash_random_neighbors_start),
                0,
                int(self.routing_train_step.item()),
                int(self.config.hash_random_neighbors_decay_steps),
            ),
            0,
        )

    def _routing_noise_scale(self) -> float:
        if not self.training:
            return 0.0
        start = float(self.config.hash_routing_noise_start)
        end = float(self.config.hash_routing_noise_end)
        if start == 0.0 and end == 0.0:
            return 0.0
        progress = min(
            float(self.routing_train_step.item())
            / float(max(int(self.config.hash_routing_noise_decay_steps), 1)),
            1.0,
        )
        return start + progress * (end - start)

    @staticmethod
    def _format_stats(
        batch_size: int,
        num_vars: int,
        num_patches: int,
        selected_count: int,
        routing_similarity: torch.Tensor,
        reference: torch.Tensor,
        continuous_code: Optional[torch.Tensor],
        neighbor_indices: torch.Tensor,
        routing_noise_scale: float,
        random_neighbor_count: int,
        st_binary_active: bool,
    ) -> Dict[str, torch.Tensor]:
        shape = (batch_size, num_vars)
        selection_count = reference.new_zeros((batch_size, num_vars))
        selection_count.scatter_add_(
            1,
            neighbor_indices.reshape(batch_size, -1),
            reference.new_ones((batch_size, num_vars * selected_count)),
        )
        selection_probability = selection_count / max(float(num_vars * selected_count), 1.0)
        normalized_entropy = -torch.sum(
            selection_probability
            * torch.log(selection_probability.clamp_min(1e-12)),
            dim=-1,
        ) / max(math.log(max(num_vars, 2)), 1e-12)
        active_ratio = (selection_count > 0).to(reference.dtype).mean(dim=-1)
        return {
            "spatial_patch_count": reference.new_full(shape, float(num_patches)).detach(),
            "selected_count": reference.new_full(shape, float(selected_count)).detach(),
            "selected_ratio": reference.new_full(
                shape,
                float(selected_count) / max(float(num_vars - 1), 1.0),
            ).detach(),
            "selected_hash_similarity": routing_similarity.mean(dim=-1).detach(),
            "hash_code_abs_mean": (
                continuous_code.abs().mean(dim=-1).detach()
                if continuous_code is not None
                else reference.new_zeros(shape)
            ),
            "routing_active_ratio": active_ratio.detach(),
            "routing_dead_node_ratio": (1.0 - active_ratio).detach(),
            "routing_selection_entropy": normalized_entropy.detach(),
            "routing_max_selection_share": selection_probability.max(dim=-1).values.detach(),
            "routing_noise_scale": reference.new_full(
                (batch_size,),
                float(routing_noise_scale),
            ).detach(),
            "random_neighbor_count": reference.new_full(
                shape,
                float(random_neighbor_count),
            ).detach(),
            "hash_neighbor_count": reference.new_full(
                shape,
                float(selected_count - random_neighbor_count)
                if continuous_code is not None
                else 0.0,
            ).detach(),
            "st_binary_active": reference.new_full(
                (batch_size,),
                float(st_binary_active),
            ).detach(),
        }

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if x.ndim != 4:
            raise ValueError("Expected [B, P, N, D], got {}".format(tuple(x.shape)))
        batch_size, num_patches, num_vars, _ = x.shape
        if num_vars == 1 or self.cross_residual_scale == 0:
            zero = x.sum() * 0.0
            self.auxiliary_loss = zero
            self.loss_breakdown = {
                "ot_metric_loss": zero.detach(),
                "ot_rank_loss": zero.detach(),
                "ot_hash_loss": zero.detach(),
                "hash_balance_loss": zero.detach(),
                "hash_quantization_loss": zero.detach(),
                "hash_decorrelation_loss": zero.detach(),
                "spatial_aux_loss": zero.detach(),
            }
            stats = {
                "spatial_patch_count": x.new_full((batch_size, num_vars), float(num_patches)),
                "selected_count": x.new_zeros((batch_size, num_vars)),
                "selected_ratio": x.new_zeros((batch_size, num_vars)),
            }
            return x, stats

        residual = x
        nodes = self.norm1(x).permute(0, 2, 1, 3).contiguous()
        continuous_code: Optional[torch.Tensor] = None
        hard_code: Optional[torch.Tensor] = None
        routing_noise_scale = 0.0
        random_neighbor_count = 0
        st_binary_active = False
        if self.config.routing_mode == "hash":
            if self.hash_encoder is None:
                raise RuntimeError("Hash routing requires a TemporalHashEncoder")
            _, continuous_code, hard_code = self.hash_encoder(nodes)
            (
                neighbor_indices,
                selected_routing_similarity,
                routing_noise_scale,
                random_neighbor_count,
                _,
                st_binary_active,
            ) = self._select_hash_neighbors(continuous_code, hard_code)
        elif self.config.routing_mode == "dense":
            neighbor_indices = self._all_neighbor_indices(
                batch_size=batch_size,
                num_vars=num_vars,
                device=x.device,
            )
            selected_routing_similarity = nodes.new_ones(neighbor_indices.shape)
        else:
            neighbor_indices, selected_routing_similarity = self._select_direct_ot_neighbors(
                x.detach().permute(0, 2, 1, 3)
            )
        selected_count = neighbor_indices.shape[-1]

        query = self.q_proj(nodes)
        key = self.k_proj(nodes)
        value = self.v_proj(nodes)
        neighbor_chunk_size = int(self.config.spatial_neighbor_chunk_size)
        if selected_count <= neighbor_chunk_size:
            neighbor_key = self._gather_nodes(key, neighbor_indices)
            patch_logits = torch.einsum(
                "bnud,bncvd->bncuv",
                query,
                neighbor_key,
            ) / math.sqrt(float(max(self.hidden_size, 1)))
            patch_logits = patch_logits / float(self.config.joint_attention_temperature)
            if self.config.hash_gate_lambda != 0:
                patch_logits = patch_logits + float(self.config.hash_gate_lambda) * torch.log(
                    selected_routing_similarity.clamp_min(float(self.config.attention_epsilon))
                ).unsqueeze(-1).unsqueeze(-1)
            flat_logits = patch_logits.permute(0, 1, 3, 2, 4).reshape(
                batch_size,
                num_vars,
                num_patches,
                selected_count * num_patches,
            )
            attention = self.dropout(torch.softmax(flat_logits, dim=-1)).reshape(
                batch_size,
                num_vars,
                num_patches,
                selected_count,
                num_patches,
            )
            neighbor_value = self._gather_nodes(value, neighbor_indices)
            context = torch.einsum("bnusv,bnsvd->bnud", attention, neighbor_value)
        else:
            running_max = query.new_full((batch_size, num_vars, num_patches, 1), -torch.inf)
            running_sum = query.new_zeros((batch_size, num_vars, num_patches))
            running_context = query.new_zeros(
                (batch_size, num_vars, num_patches, self.hidden_size)
            )
            scale = math.sqrt(float(max(self.hidden_size, 1))) * float(
                self.config.joint_attention_temperature
            )
            for start in range(0, selected_count, neighbor_chunk_size):
                end = min(start + neighbor_chunk_size, selected_count)
                chunk_indices = neighbor_indices[:, :, start:end]
                chunk_key = self._gather_nodes(key, chunk_indices)
                chunk_logits = torch.einsum(
                    "bnud,bncvd->bncuv", query, chunk_key
                ) / scale
                if self.config.hash_gate_lambda != 0:
                    chunk_logits = chunk_logits + float(self.config.hash_gate_lambda) * torch.log(
                        selected_routing_similarity[:, :, start:end].clamp_min(
                            float(self.config.attention_epsilon)
                        )
                    ).unsqueeze(-1).unsqueeze(-1)
                chunk_flat = chunk_logits.permute(0, 1, 3, 2, 4).reshape(
                    batch_size, num_vars, num_patches, (end - start) * num_patches
                )
                next_max = torch.maximum(running_max, chunk_flat.amax(dim=-1, keepdim=True))
                rescale = torch.exp(running_max - next_max)
                chunk_exp = torch.exp(chunk_flat - next_max)
                running_sum = running_sum * rescale.squeeze(-1) + chunk_exp.sum(dim=-1)
                chunk_value = self._gather_nodes(value, chunk_indices)
                chunk_weight = self.dropout(chunk_exp).reshape(
                    batch_size, num_vars, num_patches, end - start, num_patches
                )
                weighted_value = torch.einsum(
                    "bnusv,bnsvd->bnud", chunk_weight, chunk_value
                )
                running_context = running_context * rescale + weighted_value
                running_max = next_max
            context = running_context / running_sum.clamp_min(
                float(self.config.attention_epsilon)
            ).unsqueeze(-1)
        context = self.out_proj(context).permute(0, 2, 1, 3).contiguous()

        coefficient = self.cross_residual_scale
        if self.config.residual_mode == "zero_init":
            coefficient = coefficient * torch.tanh(self.residual_gate)
        mixed = residual + coefficient * self.dropout(context)
        output = mixed + coefficient * self.dropout(self.ffn(self.norm2(mixed)))

        if self.config.routing_mode == "hash":
            if continuous_code is None or hard_code is None:
                raise RuntimeError("Hash routing did not produce hash codes")
            if self.training:
                ot_hash_code = (
                    continuous_code + (hard_code - continuous_code).detach()
                    if st_binary_active
                    else continuous_code
                )
                ot_metric_loss, ot_rank_loss = self._sampled_ot_hash_losses(
                    x.detach().permute(0, 2, 1, 3),
                    ot_hash_code,
                )
            else:
                ot_metric_loss = output.sum() * 0.0
                ot_rank_loss = output.sum() * 0.0
            ot_hash_loss = ot_metric_loss + float(self.config.ot_rank_loss_weight) * ot_rank_loss
            balance, quantization, decorrelation = self._hash_regularization(continuous_code)
            aux_loss = (
                float(self.config.ot_loss_weight) * ot_hash_loss
                + float(self.config.hash_balance_loss_weight) * balance
                + float(self.config.hash_quantization_loss_weight) * quantization
                + float(self.config.hash_decorrelation_loss_weight) * decorrelation
            )
        else:
            zero = output.sum() * 0.0
            ot_metric_loss = zero
            ot_rank_loss = zero
            ot_hash_loss = zero
            balance = zero
            quantization = zero
            decorrelation = zero
            aux_loss = zero
        self.auxiliary_loss = aux_loss
        self.loss_breakdown = {
            "ot_metric_loss": ot_metric_loss.detach(),
            "ot_rank_loss": ot_rank_loss.detach(),
            "ot_hash_loss": ot_hash_loss.detach(),
            "hash_balance_loss": balance.detach(),
            "hash_quantization_loss": quantization.detach(),
            "hash_decorrelation_loss": decorrelation.detach(),
            "spatial_aux_loss": aux_loss.detach(),
            "st_binary_active": output.new_tensor(
                float(st_binary_active)
            ).detach(),
        }
        stats = self._format_stats(
            batch_size=batch_size,
            num_vars=num_vars,
            num_patches=num_patches,
            selected_count=selected_count,
            routing_similarity=selected_routing_similarity,
            reference=nodes,
            continuous_code=continuous_code,
            neighbor_indices=neighbor_indices,
            routing_noise_scale=routing_noise_scale,
            random_neighbor_count=random_neighbor_count,
            st_binary_active=st_binary_active,
        )
        return output, stats


class HashRoutedPatchSpatialEncoder(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dropout: float,
        num_layers: int,
        cross_residual_scale: float,
        config: Chronos2SpatialConfig,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                HashRoutedPatchSpatialLayer(
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    dropout=dropout,
                    cross_residual_scale=cross_residual_scale,
                    config=config,
                )
                for _ in range(int(num_layers))
            ]
        )
        self.auxiliary_loss: Optional[torch.Tensor] = None
        self.loss_breakdown: Dict[str, torch.Tensor] = {}

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        stats = None
        auxiliary_losses = []
        breakdowns = []
        for layer in self.layers:
            x, stats = layer(x)
            if layer.auxiliary_loss is not None:
                auxiliary_losses.append(layer.auxiliary_loss)
            breakdowns.append(layer.loss_breakdown)
        self.auxiliary_loss = (
            torch.stack(auxiliary_losses).sum() if auxiliary_losses else x.sum() * 0.0
        )
        keys = set().union(*(item.keys() for item in breakdowns)) if breakdowns else set()
        self.loss_breakdown = {
            key: torch.stack([item[key] for item in breakdowns if key in item]).mean()
            for key in keys
        }
        return x, stats


class Chronos2SpatialModel(_BASE.Chronos2SpatialModel):
    def __init__(self, config: Chronos2SpatialConfig) -> None:
        requested_mode = config.cross_mode
        config.cross_mode = "none"
        super().__init__(config)
        config.cross_mode = requested_mode
        self.config.cross_mode = requested_mode
        if requested_mode != "none":
            self.spatial_encoder = HashRoutedPatchSpatialEncoder(
                hidden_size=self.hidden_size,
                intermediate_size=self.cross_intermediate_size,
                dropout=config.dropout,
                num_layers=config.num_cross_layers,
                cross_residual_scale=config.cross_residual_scale,
                config=config,
            )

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
        all_tokens = hidden_states.reshape(
            batch_size,
            num_vars,
            total_tokens,
            self.hidden_size,
        ).permute(0, 2, 1, 3).contiguous()
        future_start = total_tokens - self.num_output_patches
        future_tokens = all_tokens[:, future_start:, :, :]
        if self.spatial_encoder is None:
            self._last_filter_stats = None
            return future_tokens.permute(0, 2, 1, 3).contiguous().reshape(
                batch_size * num_vars,
                self.num_output_patches,
                self.hidden_size,
            )

        context_tokens = all_tokens[:, :num_context_patches, :, :]
        spatial_tokens = torch.cat([context_tokens, future_tokens], dim=1)
        spatial_timer = self._timer_start()
        spatial_output, filter_stats = self.spatial_encoder(spatial_tokens)
        self._timer_stop("spatial_seconds", spatial_timer)
        self._last_filter_stats = filter_stats
        spatial_future = spatial_output[:, -self.num_output_patches :, :, :]
        return spatial_future.permute(0, 2, 1, 3).contiguous().reshape(
            batch_size * num_vars,
            self.num_output_patches,
            self.hidden_size,
        )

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
            raise RuntimeError("Chronos-2 loss was not computed")
        auxiliary_loss = forecast_loss.new_zeros(())
        spatial_breakdown: Dict[str, torch.Tensor] = {}
        if self.spatial_encoder is not None:
            auxiliary_loss = self.spatial_encoder.auxiliary_loss
            if auxiliary_loss is None:
                auxiliary_loss = forecast_loss.new_zeros(())
            spatial_breakdown = self.spatial_encoder.loss_breakdown
        total_loss = forecast_loss + auxiliary_loss
        self._last_loss_breakdown = {
            "forecast_loss": forecast_loss.detach(),
            **spatial_breakdown,
            "total_loss": total_loss.detach(),
        }
        return total_loss

    def semantics(self) -> Dict[str, object]:
        semantics = super().semantics()
        semantics.update(
            {
                "version": "chronos_spatial_v3_transport_hash_topk",
                "spatial_retrieval_input": "context_and_future_encoder_patches_excluding_REG",
                "spatial_apply_tokens": "context_and_future patches; decoder consumes the enhanced future subset",
                "future_value_leakage": "none; future tokens contain time encoding but no future target values",
                "spatial_attention": "transport-supervised hash final Top-K + selected-neighbor patch attention",
                "hash_top_k": self.config.hash_top_k,
                "hash_training": "scaled Softsign continuous codes during training; binary sign codes at evaluation",
                "transport_supervision": "random sampled detached Sinkhorn teacher with metric matching and OT-neighbor ranking",
                "node_gate": "log-additive continuous similarity in training and Hamming similarity in evaluation",
                "softmax_scope": "joint over every selected neighbor and all of its patches for each query patch",
                "routing_limitations": "hard Top-K currently gathers selected nodes before patch attention, so unselected nodes do not receive forecast gradients; dense pairwise hash similarity remains",
            }
        )
        return semantics
