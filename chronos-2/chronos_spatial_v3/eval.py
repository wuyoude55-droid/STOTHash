import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict

from modeling import Chronos2SpatialConfig, default_official_model_dir


THIS_DIR = Path(__file__).resolve().parent
CORE_DIR = THIS_DIR
if str(CORE_DIR) not in sys.path:
    sys.path.append(str(CORE_DIR))


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a clean STOTHash module-ablation variant")
    parser.add_argument("--family", choices=["stock", "pems", "pems_csv", "ett", "weather", "traffic"], required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--ckpt_path", default="")
    parser.add_argument("--data_path", default="")
    parser.add_argument("--official_model_dir", default=default_official_model_dir())
    parser.add_argument("--output_root", default="")
    parser.add_argument("--save_tag", default="")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--lookback_len", type=int, default=None)
    parser.add_argument("--pred_len", type=int, default=None)
    parser.add_argument("--train_stride", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--eval_stride", type=int, default=None)
    parser.add_argument("--train_ratio", type=float, default=None)
    parser.add_argument("--val_ratio", type=float, default=None)
    parser.add_argument("--test_ratio", type=float, default=None)
    parser.add_argument("--max-test-windows", type=int, default=0,
                        help="Evaluate at most N test windows (0=all).")
    parser.add_argument("--warmup-test-windows", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--no_scale", dest="scale", action="store_false")
    parser.set_defaults(scale=True)
    parser.add_argument("--scaler_std_floor", type=float, default=1e-8)

    parser.add_argument("--cross_mode", choices=["none", "selective"], default="none")
    parser.add_argument("--num_cross_layers", type=int, default=1)
    parser.add_argument("--cross_residual_scale", type=float, default=0.1)
    parser.add_argument("--cross_num_heads", type=int, default=0)
    parser.add_argument("--cross_intermediate_size", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--joint_attention_temperature", type=float, default=1.0)

    parser.add_argument("--hash_top_k", type=int, default=4)
    parser.add_argument(
        "--routing_mode",
        choices=["hash", "dense", "direct_ot"],
        default="hash",
    )
    parser.add_argument("--hash_code_dim", type=int, default=32)
    parser.add_argument("--hash_hidden_dim", type=int, default=128)
    parser.add_argument("--hash_softsign_gamma", type=float, default=64.0)
    parser.add_argument("--hash_gate_lambda", type=float, default=0.25)
    parser.add_argument("--hash_position_limit", type=int, default=64)
    parser.add_argument("--ot_pairs_per_sample", type=int, default=16)
    parser.add_argument("--transport_sinkhorn_iters", type=int, default=5)
    parser.add_argument("--transport_sinkhorn_epsilon", type=float, default=0.1)
    parser.add_argument("--ot_similarity_scale", type=float, default=0.5)
    parser.add_argument("--ot_loss_weight", type=float, default=1.0)
    parser.add_argument("--ot_rank_loss_weight", type=float, default=0.1)
    parser.add_argument("--ot_rank_margin", type=float, default=0.1)
    parser.add_argument("--hash_balance_loss_weight", type=float, default=0.01)
    parser.add_argument("--hash_quantization_loss_weight", type=float, default=0.01)
    parser.add_argument("--hash_decorrelation_loss_weight", type=float, default=0.001)
    parser.add_argument("--hash_routing_noise_start", type=float, default=0.0)
    parser.add_argument("--hash_routing_noise_end", type=float, default=0.0)
    parser.add_argument("--hash_routing_noise_decay_steps", type=int, default=1)
    parser.add_argument("--hash_random_neighbors_start", type=int, default=0)
    parser.add_argument("--hash_random_neighbors_decay_steps", type=int, default=1)
    parser.add_argument("--hash_st_binary_start_step", type=int, default=0)
    parser.add_argument("--spatial_neighbor_chunk_size", type=int, default=32)
    parser.add_argument("--direct_ot_query_chunk_size", type=int, default=256)
    parser.add_argument("--direct_ot_candidate_chunk_size", type=int, default=32)
    parser.add_argument("--backbone_batch_size", type=int, default=1024)
    parser.add_argument("--chronos_group_mode", choices=["independent", "sample"], default="independent")
    args = parser.parse_args()
    args.retention_rate = None
    args.selective_ratio = 1.0
    args.selective_threshold = None
    args.selective_top_k = int(args.hash_top_k)
    args.selective_score_mode = "patch_max"
    args.node_bias_lambda = 0.0
    return args


def config_from_args(args, num_variables: int) -> Chronos2SpatialConfig:
    return Chronos2SpatialConfig(
        official_model_dir=args.official_model_dir,
        lookback_len=int(args.lookback_len),
        pred_len=int(args.pred_len),
        max_num_variables=max(2048, int(num_variables)),
        cross_mode=args.cross_mode,
        num_cross_layers=int(args.num_cross_layers),
        cross_residual_scale=float(args.cross_residual_scale),
        cross_num_heads=int(args.cross_num_heads),
        cross_intermediate_size=int(args.cross_intermediate_size),
        dropout=float(args.dropout),
        freeze_chronos2=True,
        chronos_group_mode=args.chronos_group_mode,
        backbone_batch_size=int(args.backbone_batch_size),
        selective_ratio=1.0,
        selective_top_k=int(args.hash_top_k),
        selective_score_mode="patch_max",
        transport_sinkhorn_iters=int(args.transport_sinkhorn_iters),
        transport_sinkhorn_epsilon=float(args.transport_sinkhorn_epsilon),
        node_bias_lambda=0.0,
        joint_attention_temperature=float(args.joint_attention_temperature),
        routing_mode=str(args.routing_mode),
        hash_top_k=int(args.hash_top_k),
        hash_code_dim=int(args.hash_code_dim),
        hash_hidden_dim=int(args.hash_hidden_dim),
        hash_softsign_gamma=float(args.hash_softsign_gamma),
        hash_gate_lambda=float(args.hash_gate_lambda),
        hash_position_limit=int(args.hash_position_limit),
        ot_pairs_per_sample=int(args.ot_pairs_per_sample),
        ot_similarity_scale=float(args.ot_similarity_scale),
        ot_loss_weight=float(args.ot_loss_weight),
        ot_rank_loss_weight=float(args.ot_rank_loss_weight),
        ot_rank_margin=float(args.ot_rank_margin),
        hash_balance_loss_weight=float(args.hash_balance_loss_weight),
        hash_quantization_loss_weight=float(args.hash_quantization_loss_weight),
        hash_decorrelation_loss_weight=float(args.hash_decorrelation_loss_weight),
        hash_routing_noise_start=float(args.hash_routing_noise_start),
        hash_routing_noise_end=float(args.hash_routing_noise_end),
        hash_routing_noise_decay_steps=int(args.hash_routing_noise_decay_steps),
        hash_random_neighbors_start=int(args.hash_random_neighbors_start),
        hash_random_neighbors_decay_steps=int(args.hash_random_neighbors_decay_steps),
        hash_st_binary_start_step=int(args.hash_st_binary_start_step),
        spatial_neighbor_chunk_size=int(args.spatial_neighbor_chunk_size),
        direct_ot_query_chunk_size=int(args.direct_ot_query_chunk_size),
        direct_ot_candidate_chunk_size=int(args.direct_ot_candidate_chunk_size),
    )


def config_from_checkpoint(
    checkpoint: Dict[str, Any],
    args,
    num_variables: int,
) -> Chronos2SpatialConfig:
    extra = checkpoint.get("extra") or {}
    config = dict(extra.get("model_config") or {})
    if not config:
        return config_from_args(args, num_variables)
    legacy_fields = sorted(
        field for field in ("hash_temperature", "soft_topk_temperature")
        if field in config
    )
    if legacy_fields:
        raise ValueError(
            "Checkpoint predates the scaled-Softsign/OT-ranking update; retrain "
            "before evaluation. Legacy fields: {}".format(legacy_fields)
        )
    config["official_model_dir"] = (
        args.official_model_dir
        or config.get("official_model_dir")
        or default_official_model_dir()
    )
    config["max_num_variables"] = max(
        int(config.get("max_num_variables", 2048)),
        int(num_variables),
        2048,
    )
    config["backbone_batch_size"] = int(
        args.backbone_batch_size or config.get("backbone_batch_size", 1024)
    )
    return Chronos2SpatialConfig(**config)


def build_default_eval_tag(
    family: str,
    dataset: str,
    config: Chronos2SpatialConfig,
    seed: int,
) -> str:
    tag = "{}_{}_stothash_hashk{}_h{}".format(
        family,
        dataset,
        config.hash_top_k,
        config.hash_code_dim,
    )
    if family in {"ett", "traffic"}:
        tag += "_lb{}_pred{}".format(config.lookback_len, config.pred_len)
    return "{}_seed{}".format(tag, seed)


def _load_eval_runner():
    path = CORE_DIR / "eval_runner.py"
    spec = importlib.util.spec_from_file_location("_chronos_spatial_v3_eval_runner", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load shared V3 eval runner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    runner = _load_eval_runner()
    runner.__file__ = str(THIS_DIR / "eval.py")
    runner.EVAL_SCRIPT_VERSION = "aaai_stothash_module_ablation_eval_v1"
    runner.parse_args = parse_args
    runner.config_from_args = config_from_args
    runner.config_from_checkpoint = config_from_checkpoint
    runner.build_default_eval_tag = build_default_eval_tag
    runner.main()


if __name__ == "__main__":
    main()
