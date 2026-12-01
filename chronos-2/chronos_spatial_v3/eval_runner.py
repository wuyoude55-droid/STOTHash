import argparse
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from common import compute_metrics, ensure_dir, load_adapter_checkpoint, save_json, set_seed
from data import create_dataloaders, get_dataset_config
from modeling import (
    Chronos2SpatialConfig,
    Chronos2SpatialModel,
    default_official_model_dir,
)

try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x, **kwargs: x


EVAL_SCRIPT_VERSION = "aaai_chronos2_spatial_v3_shared_eval_runner_v1"


def parse_args():
    parser = argparse.ArgumentParser()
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

    parser.add_argument("--cross_mode", choices=["none", "full", "selective"], default="none")
    parser.add_argument("--num_cross_layers", type=int, default=1)
    parser.add_argument("--cross_residual_scale", type=float, default=0.1)
    parser.add_argument("--cross_num_heads", type=int, default=0)
    parser.add_argument("--cross_intermediate_size", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--retention_rate", type=float, default=None)
    parser.add_argument("--selective_ratio", type=float, default=1.0)
    parser.add_argument("--selective_threshold", type=float, default=None)
    parser.add_argument("--selective_top_k", type=int, default=0)
    parser.add_argument(
        "--selective_score_mode",
        choices=["patch_max", "mean_cosine", "last_dot", "transport_sinkhorn"],
        default="patch_max",
    )
    parser.add_argument("--transport_sinkhorn_iters", type=int, default=5)
    parser.add_argument("--transport_sinkhorn_epsilon", type=float, default=0.05)
    parser.add_argument("--node_bias_lambda", type=float, default=1.0)
    parser.add_argument("--joint_attention_temperature", type=float, default=1.0)
    parser.add_argument("--backbone_batch_size", type=int, default=1024)
    parser.add_argument("--chronos_group_mode", choices=["independent", "sample"], default="independent")
    return parser.parse_args()


def resolve(value: Optional[Any], default: Any) -> Any:
    return default if value is None else value


def resolve_retention_rate(args) -> float:
    return float(args.retention_rate) if args.retention_rate is not None else float(args.selective_ratio)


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
        selective_ratio=float(resolve_retention_rate(args)),
        selective_threshold=args.selective_threshold,
        selective_top_k=int(args.selective_top_k),
        selective_score_mode=args.selective_score_mode,
        transport_sinkhorn_iters=int(args.transport_sinkhorn_iters),
        transport_sinkhorn_epsilon=float(args.transport_sinkhorn_epsilon),
        node_bias_lambda=float(args.node_bias_lambda),
        joint_attention_temperature=float(args.joint_attention_temperature),
    )


def config_from_checkpoint(ckpt: Dict[str, Any], args, num_variables: int) -> Chronos2SpatialConfig:
    extra = ckpt.get("extra") or {}
    cfg = dict(extra.get("model_config") or {})
    if not cfg:
        return config_from_args(args, num_variables)
    cfg["official_model_dir"] = args.official_model_dir or cfg.get("official_model_dir") or default_official_model_dir()
    cfg["max_num_variables"] = max(int(cfg.get("max_num_variables", 2048)), int(num_variables), 2048)
    cfg["backbone_batch_size"] = int(args.backbone_batch_size or cfg.get("backbone_batch_size", 1024))
    return Chronos2SpatialConfig(**cfg)


def build_default_eval_tag(family: str, dataset: str, model_config: Chronos2SpatialConfig, seed: int) -> str:
    tag = "{}_{}_{}".format(family, dataset, model_config.cross_mode)
    if family in {"ett", "traffic"}:
        tag += "_lb{}_pred{}".format(model_config.lookback_len, model_config.pred_len)
    if model_config.chronos_group_mode != "independent":
        tag += "_group{}".format(model_config.chronos_group_mode)
    if model_config.cross_mode == "selective":
        if int(model_config.selective_top_k) > 0:
            tag += "_top{}".format(model_config.selective_top_k)
        else:
            ratio = str(model_config.selective_ratio).replace(".", "p")
            tag += "_r{}".format(ratio)
        tag += "_{}".format(model_config.selective_score_mode)
        if model_config.selective_score_mode == "transport_sinkhorn":
            eps = str(model_config.transport_sinkhorn_epsilon).replace(".", "p").replace("-", "m")
            tag += "_sink{}_eps{}".format(model_config.transport_sinkhorn_iters, eps)
        lam = str(model_config.node_bias_lambda).replace(".", "p").replace("-", "m")
        tau = str(model_config.joint_attention_temperature).replace(".", "p").replace("-", "m")
        tag += "_nbl{}_tau{}".format(lam, tau)
    return "{}_seed{}".format(tag, seed)


def resolve_output_root(args, model_config: Chronos2SpatialConfig) -> str:
    if args.output_root:
        return args.output_root
    if args.ckpt_path:
        ckpt_path = Path(args.ckpt_path).resolve()
        if ckpt_path.parent.name == "checkpoints":
            return str(ckpt_path.parent.parent)
    tag = build_default_eval_tag(args.family, args.dataset, model_config, args.seed)
    return os.path.join(os.path.dirname(__file__), "runs", tag)


def resolve_save_tag(args) -> str:
    if args.save_tag:
        return args.save_tag
    if args.ckpt_path:
        stem = Path(args.ckpt_path).stem
        if stem in {"best", "last"}:
            return stem
        return "adapter_eval"
    return "official_baseline"


def summarize_stats(values):
    if not values:
        return None
    out = {}
    keys = set().union(*[set(v.keys()) for v in values if isinstance(v, dict)])
    for key in sorted(keys):
        tensors = [v[key].reshape(-1).detach().float().cpu() for v in values if key in v]
        if tensors:
            x = torch.cat(tensors, dim=0)
            out[key + "_mean"] = float(x.mean().item())
            out[key + "_count"] = int(x.numel())
    return out


def sync_if_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def reset_cuda_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def cuda_peak_memory_mib(device: torch.device) -> Dict[str, Optional[float]]:
    if device.type != "cuda":
        return {
            "test_peak_memory_allocated_mib": None,
            "test_peak_memory_reserved_mib": None,
        }
    return {
        "test_peak_memory_allocated_mib": float(
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        ),
        "test_peak_memory_reserved_mib": float(
            torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        ),
    }


@torch.no_grad()
def run_test(model, loader, device, warmup_test_windows=0):
    model.eval()
    model.set_timing_enabled(True)
    ys = []
    preds = []
    filter_stats = []
    timing_sums: Dict[str, float] = {
        "test_model_forward_seconds": 0.0,
        "temporal_encode_seconds": 0.0,
        "transport_seconds": 0.0,
        "spatial_seconds": 0.0,
        "decode_seconds": 0.0,
    }
    reset_cuda_peak_memory(device)
    sync_if_cuda()
    loop_start = time.perf_counter()
    for batch_idx, (x, y) in enumerate(tqdm(loader, desc="Testing")):
        x = x.to(device)
        y = y.to(device)
        if batch_idx < int(warmup_test_windows):
            _ = model.predict(x, reduce="median")
            sync_if_cuda()
            if batch_idx + 1 == int(warmup_test_windows):
                reset_cuda_peak_memory(device)
                sync_if_cuda()
                loop_start = time.perf_counter()
            continue
        sync_if_cuda()
        forward_start = time.perf_counter()
        pred = model.predict(x, reduce="median")
        sync_if_cuda()
        timing_sums["test_model_forward_seconds"] += time.perf_counter() - forward_start
        batch_timing = model.get_last_timing() or {}
        for key in ["temporal_encode_seconds", "transport_seconds", "spatial_seconds", "decode_seconds"]:
            timing_sums[key] += float(batch_timing.get(key, 0.0))
        ys.append(y.cpu())
        preds.append(pred.cpu())
        fs = model.get_last_filter_stats()
        if fs is not None:
            filter_stats.append(fs)
    sync_if_cuda()
    test_loop_seconds = time.perf_counter() - loop_start
    model.set_timing_enabled(False)
    if not ys:
        raise ValueError("Test split has no examples.")
    y_true = torch.cat(ys, dim=0)
    y_pred = torch.cat(preds, dim=0)
    metrics = compute_metrics(y_true, y_pred)
    metrics["total_windows"] = int(y_true.shape[0])
    timing_sums["test_loop_seconds"] = float(test_loop_seconds)
    timing_sums["test_loop_seconds_per_window"] = float(
        test_loop_seconds / max(metrics["total_windows"], 1)
    )
    timing_sums["test_model_forward_seconds_per_window"] = float(
        timing_sums["test_model_forward_seconds"] / max(metrics["total_windows"], 1)
    )
    timing_sums.update(cuda_peak_memory_mib(device))
    return metrics, summarize_stats(filter_stats), timing_sums


def main():
    args = parse_args()
    setup_start = time.perf_counter()
    print("[ScriptVersion] eval.py={}".format(EVAL_SCRIPT_VERSION))
    set_seed(args.seed)
    dataset_cfg = get_dataset_config(args.family, args.dataset)
    args.data_path = args.data_path or dataset_cfg["data_path"]
    args.lookback_len = resolve(args.lookback_len, dataset_cfg["default_lookback_len"])
    args.pred_len = resolve(args.pred_len, dataset_cfg["default_pred_len"])
    args.batch_size = resolve(args.batch_size, dataset_cfg["default_batch_size"])
    args.train_stride = resolve(args.train_stride, dataset_cfg["default_train_stride"])
    args.eval_stride = resolve(args.eval_stride, dataset_cfg["default_eval_stride"])
    args.train_ratio = resolve(args.train_ratio, dataset_cfg["default_train_ratio"])
    args.val_ratio = resolve(args.val_ratio, dataset_cfg["default_val_ratio"])
    args.test_ratio = resolve(args.test_ratio, dataset_cfg["default_test_ratio"])
    args.split_mode = dataset_cfg.get("split_mode", "ratio")
    args.skip_first_col = dataset_cfg.get("skip_first_col", True)
    args.sheet_name = dataset_cfg.get("sheet_name")

    _, _, test_loader, meta = create_dataloaders(
        family=args.family,
        data_path=args.data_path,
        lookback_len=int(args.lookback_len),
        pred_len=int(args.pred_len),
        batch_size=int(args.batch_size),
        eval_batch_size=args.eval_batch_size,
        train_ratio=float(args.train_ratio),
        val_ratio=float(args.val_ratio),
        test_ratio=float(args.test_ratio),
        split_mode=args.split_mode,
        skip_first_col=args.skip_first_col,
        sheet_name=args.sheet_name,
        train_stride=int(args.train_stride),
        eval_stride=int(args.eval_stride),
        max_test_windows=(int(args.max_test_windows) + int(args.warmup_test_windows)) if int(args.max_test_windows) > 0 else None,
        num_workers=int(args.num_workers),
        scale=bool(args.scale),
        scaler_std_floor=float(args.scaler_std_floor),
    )
    if meta["test_windows"] <= 0:
        raise ValueError("Test split has no windows: {}".format(meta))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_adapter_checkpoint(args.ckpt_path, device) if args.ckpt_path else None
    model_config = (
        config_from_checkpoint(ckpt, args, meta["num_variables"])
        if ckpt is not None
        else config_from_args(args, meta["num_variables"])
    )
    model = Chronos2SpatialModel(model_config).to(device)
    load_info = None
    if ckpt is not None:
        load_info = model.load_adapter_state_dict(ckpt["adapter_state_dict"], strict=True)
        load_info["checkpoint_path"] = args.ckpt_path
        print(
            "[Checkpoint] path={} missing_adapter={} unexpected={}".format(
                args.ckpt_path,
                len(load_info.get("missing_adapter", [])),
                len(load_info.get("unexpected", [])),
            )
        )

    eval_setup_seconds = time.perf_counter() - setup_start
    metrics, filter_stats, timing = run_test(model, test_loader, device, args.warmup_test_windows)
    if int(args.max_test_windows) > 0 and int(metrics["total_windows"]) != int(args.max_test_windows):
        raise RuntimeError(
            "Profiling test window count mismatch: "
            f"expected={int(args.max_test_windows)} measured={int(metrics['total_windows'])}."
        )
    timing["eval_setup_seconds"] = float(eval_setup_seconds)
    timing["eval_total_seconds_excluding_json"] = float(eval_setup_seconds + timing["test_loop_seconds"])
    test_model_forward_seconds = max(float(timing["test_model_forward_seconds"]), 1e-12)
    timing["windows_per_second"] = float(metrics["total_windows"] / test_model_forward_seconds)
    timing["series_windows_per_second"] = float(
        metrics["total_windows"] * meta["num_variables"] / test_model_forward_seconds
    )

    output_root = resolve_output_root(args, model_config)
    result_dir = os.path.join(output_root, "results")
    ensure_dir(result_dir)
    save_tag = resolve_save_tag(args)
    checkpoint_stem = Path(args.ckpt_path).stem if args.ckpt_path else None
    summary = {
        "protocol_deviations": meta["protocol_deviations"],
        "eval_script_version": EVAL_SCRIPT_VERSION,
        "family": args.family,
        "dataset": args.dataset,
        "ckpt_path": args.ckpt_path or None,
        "checkpoint_path": args.ckpt_path or None,
        "cross_mode": model_config.cross_mode,
        "chronos_group_mode": model_config.chronos_group_mode,
        "retention_rate": model_config.selective_ratio,
        "selective_ratio": model_config.selective_ratio,
        "selective_top_k": model_config.selective_top_k,
        "selective_score_mode": model_config.selective_score_mode,
        "node_bias_lambda": model_config.node_bias_lambda,
        "joint_attention_temperature": model_config.joint_attention_temperature,
        "metric_scope": "all_variables_avg",
        "metric_space": meta.get("scaling", {}).get("metric_space", "unknown"),
        "output_root_resolved": output_root,
        "save_tag_resolved": save_tag,
        "checkpoint_stem": checkpoint_stem,
        "load_info": load_info,
        "meta": meta,
        "runtime": {
            "seed": args.seed,
            "batch_size": int(args.batch_size),
            "train_ratio": float(args.train_ratio),
            "val_ratio": float(args.val_ratio),
            "test_ratio": float(args.test_ratio),
            "split_mode": args.split_mode,
            "skip_first_col": args.skip_first_col,
            "train_stride": int(args.train_stride),
            "eval_stride": int(args.eval_stride),
            "val_stride": int(args.eval_stride),
            "test_stride": int(args.eval_stride),
            "data_path": args.data_path,
            "cross_mode": model_config.cross_mode,
            "chronos_group_mode": model_config.chronos_group_mode,
            "retention_rate": model_config.selective_ratio,
            "selective_ratio": model_config.selective_ratio,
            "selective_top_k": model_config.selective_top_k,
            "selective_score_mode": model_config.selective_score_mode,
            "node_bias_lambda": model_config.node_bias_lambda,
            "joint_attention_temperature": model_config.joint_attention_temperature,
            "checkpoint_path": args.ckpt_path or None,
            "metric_scope": "all_variables_avg",
            "metric_space": meta.get("scaling", {}).get("metric_space", "unknown"),
            "eval_script_version": EVAL_SCRIPT_VERSION,
        },
        "model_config": asdict(model.config),
        "semantics": model.semantics(),
        "metrics": metrics,
        "filter_stats": filter_stats,
        "timing": timing,
    }
    save_json(summary, os.path.join(result_dir, "eval_{}.json".format(save_tag)))
    print(
        "[Eval] MSE={:.6f} MAE={:.6f} RMSE={:.6f} sMAPE={:.3f} windows={} metric_space={}".format(
            metrics["MSE"],
            metrics["MAE"],
            metrics["RMSE"],
            metrics["sMAPE"],
            metrics["total_windows"],
            meta.get("scaling", {}).get("metric_space", "unknown"),
        )
    )
    print(
        "[Timing] setup={:.3f}s test_loop={:.3f}s model_forward={:.3f}s forward_per_window={:.6f}s peak_alloc={:.1f}MiB transport={:.3f}s spatial={:.3f}s windows_per_s={:.3f} series_windows_per_s={:.3f}".format(
            timing["eval_setup_seconds"],
            timing["test_loop_seconds"],
            timing["test_model_forward_seconds"],
            timing["test_model_forward_seconds_per_window"],
            timing["test_peak_memory_allocated_mib"] or 0.0,
            timing["transport_seconds"],
            timing["spatial_seconds"],
            timing["windows_per_second"],
            timing["series_windows_per_second"],
        )
    )


if __name__ == "__main__":
    main()
