"""Run the four module-level STOTHash ablations from one clean definition."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
VARIANTS = ("chronos2", "dense_otsa", "full_stothash", "direct_ot_oracle")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--official_model_dir", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--lookback_len", type=int, required=True)
    parser.add_argument("--pred_len", type=int, required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--eval_batch_size", type=int, default=0)
    parser.add_argument("--backbone_batch_size", type=int, default=64)
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--train_ratio", type=float, required=True)
    parser.add_argument("--val_ratio", type=float, required=True)
    parser.add_argument("--test_ratio", type=float, required=True)
    parser.add_argument("--train_fraction", type=float, default=1.0)
    parser.add_argument("--train_stride", type=int, default=1)
    parser.add_argument("--val_stride", type=int, default=1)
    parser.add_argument("--eval_stride", type=int, default=1)
    parser.add_argument("--hash_top_k", type=int, default=4)
    parser.add_argument("--hash_gate_lambda", type=float, default=0.25)
    parser.add_argument("--spatial_neighbor_chunk_size", type=int, default=32)
    parser.add_argument("--direct_ot_query_chunk_size", type=int, default=256)
    parser.add_argument("--direct_ot_candidate_chunk_size", type=int, default=256)
    parser.add_argument("--run", action="store_true", help="Execute commands; default prints the plan.")
    return parser.parse_args()


def common_args(args: argparse.Namespace) -> list[str]:
    eval_batch_size = args.eval_batch_size or args.batch_size
    return [
        "--family", args.family,
        "--dataset", args.dataset,
        "--data_path", args.data_path,
        "--official_model_dir", args.official_model_dir,
        "--seed", str(args.seed),
        "--lookback_len", str(args.lookback_len),
        "--pred_len", str(args.pred_len),
        "--batch_size", str(args.batch_size),
        "--eval_batch_size", str(eval_batch_size),
        "--backbone_batch_size", str(args.backbone_batch_size),
        "--train_stride", str(args.train_stride),
        "--eval_stride", str(args.eval_stride),
        "--train_ratio", str(args.train_ratio),
        "--val_ratio", str(args.val_ratio),
        "--test_ratio", str(args.test_ratio),
        "--num_workers", "0",
        "--num_cross_layers", "1",
        "--cross_residual_scale", "0.1",
        "--dropout", "0.1",
        "--hash_top_k", str(args.hash_top_k),
        "--hash_code_dim", "128",
        "--hash_hidden_dim", "128",
        "--hash_softsign_gamma", "64",
        "--hash_position_limit", "64",
        "--ot_pairs_per_sample", "16",
        "--transport_sinkhorn_iters", "5",
        "--transport_sinkhorn_epsilon", "0.1",
        "--ot_similarity_scale", "0.5",
        "--spatial_neighbor_chunk_size", str(args.spatial_neighbor_chunk_size),
        "--direct_ot_query_chunk_size", str(args.direct_ot_query_chunk_size),
        "--direct_ot_candidate_chunk_size", str(args.direct_ot_candidate_chunk_size),
    ]


def variant_args(variant: str, args: argparse.Namespace) -> list[str]:
    if variant == "full_stothash":
        return [
            "--cross_mode", "selective", "--routing_mode", "hash",
            "--hash_gate_lambda", str(args.hash_gate_lambda),
            "--ot_loss_weight", "1.0", "--ot_rank_loss_weight", "0.1",
            "--ot_rank_margin", "0.1",
            "--hash_balance_loss_weight", "0.1",
            "--hash_quantization_loss_weight", "0.1",
            "--hash_decorrelation_loss_weight", "0.01",
        ]
    if variant == "dense_otsa":
        return [
            "--cross_mode", "selective", "--routing_mode", "dense",
            "--hash_gate_lambda", "0",
            "--ot_loss_weight", "0", "--ot_rank_loss_weight", "0",
            "--hash_balance_loss_weight", "0",
            "--hash_quantization_loss_weight", "0",
            "--hash_decorrelation_loss_weight", "0",
        ]
    if variant == "direct_ot_oracle":
        return [
            "--cross_mode", "selective", "--routing_mode", "direct_ot",
            "--hash_gate_lambda", str(args.hash_gate_lambda),
            "--ot_loss_weight", "0", "--ot_rank_loss_weight", "0",
            "--hash_balance_loss_weight", "0",
            "--hash_quantization_loss_weight", "0",
            "--hash_decorrelation_loss_weight", "0",
        ]
    if variant == "chronos2":
        return ["--cross_mode", "none"]
    raise ValueError("Unknown variant: {}".format(variant))


def run_command(command: list[str], execute: bool) -> None:
    print(" ".join(command))
    if execute:
        subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    root = Path(args.output_root).resolve()
    base = common_args(args)
    deviations = []
    if args.train_fraction != 1.0:
        deviations.append("train_fraction={} (reduced training-window sample)".format(args.train_fraction))
    if args.train_stride != 1:
        deviations.append(f"train_stride={args.train_stride} (standard protocol uses 1)")
    if args.eval_stride != 1:
        deviations.append(f"test_stride={args.eval_stride} (standard protocol uses 1)")
    expected_split = (0.6, 0.2, 0.2) if args.family in {"pems", "pems_csv"} else (0.7, 0.1, 0.2)
    if any(abs(a - b) > 1e-6 for a, b in zip((args.train_ratio, args.val_ratio, args.test_ratio), expected_split)):
        deviations.append(f"split differs from {expected_split}")
    if args.val_stride != 1:
        deviations.append("validation_stride={} (formal TSLib default is 1)".format(args.val_stride))
    if args.lookback_len != 96:
        deviations.append("lookback_len={} (user-requested deviation from common LTSF default 96)".format(args.lookback_len))
    protocol = {
        "dataset": args.dataset,
        "family": args.family,
        "data_path": args.data_path,
        "lookback_len": args.lookback_len,
        "pred_len": args.pred_len,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size or args.batch_size,
        "num_epochs": args.num_epochs,
        "seed": args.seed,
        "split": [args.train_ratio, args.val_ratio, args.test_ratio],
        "strides": {"train": args.train_stride, "validation": args.val_stride, "test": args.eval_stride},
        "train_fraction": args.train_fraction,
        "metric_space": "train_standardized",
        "scaling": "per-variable train-only mean/std",
        "checkpoint_selection": "minimum validation MSE",
        "full_stothash_weights": {"ot": 1.0, "ot_rank": 0.1},
        "protocol_deviations": deviations,
        "variants": list(VARIANTS),
    }
    if args.run:
        root.mkdir(parents=True, exist_ok=False)
        (root / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

    for variant in VARIANTS:
        output = root / variant / "H{}".format(args.pred_len)
        settings = variant_args(variant, args)
        if variant == "chronos2":
            command = [sys.executable, str(HERE / "eval.py"), *base, *settings, "--output_root", str(output), "--save_tag", "official"]
            run_command(command, args.run)
            continue
        train = [
            sys.executable, str(HERE / "train.py"), *base, *settings,
            "--val_stride", str(args.val_stride),
            "--train_fraction", str(args.train_fraction),
            "--num_epochs", str(args.num_epochs), "--patience", "0",
            "--lr", "1e-4", "--weight_decay", "1e-4", "--grad_clip", "1.0",
            "--output_root", str(output),
        ]
        eval_command = [
            sys.executable, str(HERE / "eval.py"), *base, *settings,
            "--ckpt_path", str(output / "checkpoints" / "best.pt"),
            "--output_root", str(output), "--save_tag", "best_test",
        ]
        run_command(train, args.run)
        run_command(eval_command, args.run)


if __name__ == "__main__":
    main()
