import argparse
import json
import os
import random
import shutil
import time
from dataclasses import asdict
from typing import Any, Dict, Optional

import numpy as np
import torch

from common import count_parameters, ensure_dir, save_adapter_checkpoint, save_json, set_seed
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


TRAIN_SCRIPT_VERSION = "aaai_chronos2_spatial_v3_shared_train_runner_v1"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=["stock", "pems", "pems_csv", "ett", "weather", "traffic"], required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data_path", default="")
    parser.add_argument("--official_model_dir", default=default_official_model_dir())
    parser.add_argument("--output_root", default="")
    parser.add_argument("--run_name", default="")
    parser.add_argument("--seed", type=int, default=1234)

    parser.add_argument("--lookback_len", type=int, default=None)
    parser.add_argument("--pred_len", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--train_stride", type=int, default=None)
    parser.add_argument("--eval_stride", type=int, default=None)
    parser.add_argument("--val_stride", type=int, default=10)
    parser.add_argument("--train_ratio", type=float, default=None)
    parser.add_argument("--val_ratio", type=float, default=None)
    parser.add_argument("--test_ratio", type=float, default=None)
    parser.add_argument("--train_fraction", type=float, default=1.0)
    parser.add_argument("--max-batches", type=int, default=0,
                        help="Exit training after N batches (0=all).")
    parser.add_argument("--warmup-train-batches", type=int, default=0)
    parser.add_argument("--max-val-windows", type=int, default=0,
                        help="Evaluate at most N validation windows per epoch (0=all).")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--no_scale", dest="scale", action="store_false")
    parser.set_defaults(scale=True)
    parser.add_argument("--scaler_std_floor", type=float, default=1e-8)

    parser.add_argument("--cross_mode", choices=["full", "selective"], default="selective")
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
    # Preserve the inherited V3 defaults unless explicitly overridden.  Exposing
    # these two fields lets direct train_runner.py launches run controlled hash
    # dimension ablations without changing any of the other V3 semantics.
    parser.add_argument("--hash_code_dim", type=int, default=128)
    parser.add_argument("--hash_hidden_dim", type=int, default=0)

    parser.add_argument("--backbone_batch_size", type=int, default=1024)
    parser.add_argument("--chronos_group_mode", choices=["independent", "sample"], default="independent")
    parser.add_argument("--unfreeze_chronos2", dest="freeze_chronos2", action="store_false")
    parser.set_defaults(freeze_chronos2=True)

    parser.add_argument("--num_epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--resume_checkpoint", default="")
    parser.add_argument("--resume_summary", default="")
    parser.add_argument("--patience", type=int, default=3)
    return parser.parse_args()


def resolve(value: Optional[Any], default: Any) -> Any:
    return default if value is None else value


def resolve_retention_rate(args) -> float:
    return float(args.retention_rate) if args.retention_rate is not None else float(args.selective_ratio)


def build_model_config(args, num_variables: int) -> Chronos2SpatialConfig:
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
        freeze_chronos2=bool(args.freeze_chronos2),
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
        hash_code_dim=int(args.hash_code_dim),
        hash_hidden_dim=int(args.hash_hidden_dim),
    )


def build_default_run_tag(args) -> str:
    tag = "{}_{}_{}".format(args.family, args.dataset, args.cross_mode)
    if args.family in {"ett", "traffic"}:
        tag += "_lb{}_pred{}".format(args.lookback_len, args.pred_len)
    elif args.family == "weather":
        tag += "_trstride{}".format(args.train_stride)
    if args.chronos_group_mode != "independent":
        tag += "_group{}".format(args.chronos_group_mode)
    if args.cross_mode == "selective":
        if int(args.selective_top_k) > 0:
            tag += "_top{}".format(args.selective_top_k)
        else:
            ratio = str(resolve_retention_rate(args)).replace(".", "p")
            tag += "_r{}".format(ratio)
        tag += "_{}".format(args.selective_score_mode)
        if args.selective_score_mode == "transport_sinkhorn":
            eps = str(args.transport_sinkhorn_epsilon).replace(".", "p").replace("-", "m")
            tag += "_sink{}_eps{}".format(args.transport_sinkhorn_iters, eps)
        lam = str(args.node_bias_lambda).replace(".", "p").replace("-", "m")
        tau = str(args.joint_attention_temperature).replace(".", "p").replace("-", "m")
        tag += "_nbl{}_tau{}".format(lam, tau)
    return "{}_seed{}".format(tag, args.seed)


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


def detach_stats_to_cpu(stats):
    """Release per-batch diagnostic tensors from GPU without changing values."""
    if stats is None:
        return None
    return {
        key: value.detach().float().cpu() if torch.is_tensor(value) else value
        for key, value in stats.items()
    }


def sync_if_cuda_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_cuda_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def cuda_peak_memory_mib(device: torch.device) -> Dict[str, Optional[float]]:
    if device.type != "cuda":
        return {
            "train_peak_memory_allocated_mib": None,
            "train_peak_memory_reserved_mib": None,
        }
    return {
        "train_peak_memory_allocated_mib": float(
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        ),
        "train_peak_memory_reserved_mib": float(
            torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        ),
    }


def collect_trainable_report(model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
    named_params = list(model.named_parameters())
    trainable_names = [name for name, param in named_params if param.requires_grad]
    trainable_param_ids = {id(param) for _, param in named_params if param.requires_grad}
    optimizer_params = []
    if optimizer is not None:
        optimizer_params = [param for group in optimizer.param_groups for param in group["params"]]
    optimizer_param_ids = {id(param) for param in optimizer_params}
    param_name_by_id = {id(param): name for name, param in named_params}
    optimizer_names = [param_name_by_id.get(id(param), "<unknown>") for param in optimizer_params]
    total = sum(param.numel() for _, param in named_params)
    trainable = sum(param.numel() for _, param in named_params if param.requires_grad)
    return {
        "trainable_param_count": int(trainable),
        "total_param_count": int(total),
        "trainable_ratio": float(trainable / max(total, 1)),
        "trainable_name_count": len(trainable_names),
        "trainable_names_head": trainable_names[:50],
        "optimizer_param_count": int(sum(param.numel() for param in optimizer_params)),
        "optimizer_name_count": len(optimizer_names),
        "optimizer_names_head": optimizer_names[:50],
        "requires_grad_missing_from_optimizer": [
            name
            for name, param in named_params
            if param.requires_grad and id(param) not in optimizer_param_ids
        ],
        "optimizer_params_without_requires_grad": [
            name
            for name, param in named_params
            if (not param.requires_grad) and id(param) in optimizer_param_ids
        ],
        "optimizer_covers_all_trainable": trainable_param_ids == optimizer_param_ids,
    }


@torch.inference_mode()
def evaluate(model, loader, device, seed: int) -> Dict[str, Any]:
    py_rng = random.getstate()
    np_rng = np.random.get_state()
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        set_seed(seed)
        model.eval()
        mae_sum = 0.0
        mse_sum = 0.0
        count = 0
        filter_stats = []
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pred = model.predict(x, reduce="median")
            mae_sum += torch.sum(torch.abs(pred - y)).item()
            mse_sum += torch.sum((pred - y) ** 2).item()
            count += y.numel()
            fs = model.get_last_filter_stats()
            if fs is not None:
                filter_stats.append(detach_stats_to_cpu(fs))
        if count == 0:
            raise ValueError("Validation split has no examples.")
        mse = mse_sum / count
        result = {"MSE": mse, "MAE": mae_sum / count, "RMSE": mse ** 0.5}
        fs = summarize_stats(filter_stats)
        if fs:
            result["filter_stats"] = fs
        return result
    finally:
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


def main():
    args = parse_args()
    max_batches = int(getattr(args, "max_batches", 0) or 0)
    warmup_train_batches = int(getattr(args, "warmup_train_batches", 0) or 0)
    print("[ScriptVersion] train.py={}".format(TRAIN_SCRIPT_VERSION))
    set_seed(args.seed)
    dataset_cfg = get_dataset_config(args.family, args.dataset)

    args.data_path = args.data_path or dataset_cfg["data_path"]
    args.lookback_len = resolve(args.lookback_len, dataset_cfg["default_lookback_len"])
    args.pred_len = resolve(args.pred_len, dataset_cfg["default_pred_len"])
    args.batch_size = resolve(args.batch_size, dataset_cfg["default_batch_size"])
    args.train_stride = resolve(args.train_stride, dataset_cfg["default_train_stride"])
    args.eval_stride = resolve(args.eval_stride, dataset_cfg["default_eval_stride"])
    args.val_stride = resolve(args.val_stride, args.eval_stride)
    args.train_ratio = resolve(args.train_ratio, dataset_cfg["default_train_ratio"])
    args.val_ratio = resolve(args.val_ratio, dataset_cfg["default_val_ratio"])
    args.test_ratio = resolve(args.test_ratio, dataset_cfg["default_test_ratio"])
    args.split_mode = dataset_cfg.get("split_mode", "ratio")
    args.skip_first_col = dataset_cfg.get("skip_first_col", True)
    args.sheet_name = dataset_cfg.get("sheet_name")

    tag = args.run_name or build_default_run_tag(args)
    output_root = args.output_root or os.path.join(os.path.dirname(__file__), "runs", tag)
    ckpt_dir = os.path.join(output_root, "checkpoints")
    result_dir = os.path.join(output_root, "results")
    ensure_dir(ckpt_dir)
    ensure_dir(result_dir)

    train_loader, val_loader, _, meta = create_dataloaders(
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
        num_workers=int(args.num_workers),
        train_fraction=float(args.train_fraction),
        max_batches=int(getattr(args, "max_batches", 0) or 0),
        max_val_windows=int(getattr(args, "max_val_windows", 0) or 0),
        val_stride=int(args.val_stride),
        test_stride=int(args.eval_stride),
        scale=bool(args.scale),
        scaler_std_floor=float(args.scaler_std_floor),
    )
    if meta["train_windows"] <= 0 or meta["val_windows"] <= 0:
        raise ValueError("Train/val split has no windows: {}".format(meta))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = build_model_config(args, meta["num_variables"])
    model = Chronos2SpatialModel(model_config).to(device)
    pre_optimizer_report = collect_trainable_report(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters. Use eval.py with cross_mode=none for the official baseline.")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    trainable_report = collect_trainable_report(model, optimizer)
    if trainable_report["requires_grad_missing_from_optimizer"] or trainable_report["optimizer_params_without_requires_grad"]:
        raise RuntimeError("Optimizer/trainable parameter mismatch: {}".format(trainable_report))

    runtime = {
        "family": args.family,
        "dataset": args.dataset,
        "data_path": args.data_path,
        "output_root": output_root,
        "seed": args.seed,
        "lookback_len": int(args.lookback_len),
        "pred_len": int(args.pred_len),
        "official_model_dir": args.official_model_dir,
        "batch_size": int(args.batch_size),
        "eval_batch_size": int(args.eval_batch_size or args.batch_size),
        "backbone_batch_size": int(args.backbone_batch_size),
        "train_stride": int(args.train_stride),
        "eval_stride": int(args.eval_stride),
        "val_stride": int(args.val_stride),
        "test_stride": int(args.eval_stride),
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "train_fraction": float(args.train_fraction),
        "max_val_windows": int(getattr(args, "max_val_windows", 0) or 0),
        "train_sampling": meta.get("train_sampling"),
        "train_windows_full": meta.get("train_windows_full"),
        "split_mode": args.split_mode,
        "skip_first_col": args.skip_first_col,
        "sheet_name": args.sheet_name,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "num_epochs": args.num_epochs,
        "patience": int(getattr(args, "patience", 0) or 0),
        "cross_mode": args.cross_mode,
        "chronos_group_mode": args.chronos_group_mode,
        "retention_rate": resolve_retention_rate(args),
        "selective_ratio": model.config.selective_ratio,
        "selective_top_k": int(model.config.selective_top_k),
        "selective_score_mode": model.config.selective_score_mode,
        "node_bias_lambda": model.config.node_bias_lambda,
        "joint_attention_temperature": model.config.joint_attention_temperature,
        "metric_scope": "all_variables_avg",
        "metric_space": meta.get("scaling", {}).get("metric_space", "unknown"),
        "train_script_version": TRAIN_SCRIPT_VERSION,
    }
    runtime["protocol_deviations"] = meta["protocol_deviations"]
    save_json(runtime, os.path.join(result_dir, "config.json"))
    summary = {
        "protocol_deviations": meta["protocol_deviations"],
        "train_script_version": TRAIN_SCRIPT_VERSION,
        "runtime": runtime,
        "meta": meta,
        "model_config": asdict(model.config),
        "semantics": model.semantics(),
        "parameter_counts": count_parameters(model),
        "pre_optimizer_trainable_report": pre_optimizer_report,
        "trainable_report": trainable_report,
        "history": [],
    }
    print(
        "[Trainable] count={} ratio={:.8f}".format(
            trainable_report["trainable_param_count"],
            trainable_report["trainable_ratio"],
        )
    )
    print("[Trainable] first_names={}".format(trainable_report["trainable_names_head"]))
    save_json(summary, os.path.join(result_dir, "train_summary.json"))

    checkpoint_extra = {
        "runtime": runtime,
        "meta": meta,
        "model_config": asdict(model.config),
        "semantics": model.semantics(),
        "metric_scope": "all_variables_avg",
        "metric_space": meta.get("scaling", {}).get("metric_space", "unknown"),
        "trainable_report": trainable_report,
        "train_script_version": TRAIN_SCRIPT_VERSION,
    }

    best_val_mse = float("inf")
    best_epoch = 0
    start_epoch = 1
    if getattr(args, "resume_checkpoint", ""):
        ckpt = torch.load(args.resume_checkpoint, map_location=device)
        load_info = model.load_adapter_state_dict(ckpt["adapter_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_mse = float(ckpt.get("best_val_mse", ckpt.get("best_val_metric", best_val_mse)))
        best_epoch = int(ckpt.get("epoch", 0))
        if getattr(args, "resume_summary", "") and os.path.exists(args.resume_summary):
            with open(args.resume_summary, "r", encoding="utf-8") as f:
                previous_summary = json.load(f)
            summary["history"] = previous_summary.get("history", [])
            best_epoch = int(previous_summary.get("best_epoch", best_epoch))
            best_val_mse = float(previous_summary.get("best_val_mse", best_val_mse))
        summary["resume"] = {
            "checkpoint": args.resume_checkpoint,
            "summary": getattr(args, "resume_summary", ""),
            "loaded_epoch": int(ckpt.get("epoch", 0)),
            "start_epoch": start_epoch,
            "load_info": load_info,
        }
        summary["best_val_mse"] = best_val_mse
        summary["selection_metric"] = "validation_MSE"
        summary["best_epoch"] = best_epoch
        save_json(summary, os.path.join(result_dir, "train_summary.json"))
        print(
            "[Resume] checkpoint={} loaded_epoch={} start_epoch={} best_val_MSE={:.6f}@{}".format(
                args.resume_checkpoint,
                int(ckpt.get("epoch", 0)),
                start_epoch,
                best_val_mse,
                best_epoch,
            )
        )

    for epoch in range(start_epoch, int(args.num_epochs) + 1):
        model.train()
        total_loss = 0.0
        batches = 0
        train_samples = 0
        loss_breakdowns = []
        train_filter_stats = []
        reset_cuda_peak_memory(device)
        sync_if_cuda_device(device)
        train_start = time.perf_counter()
        warmup_seen = 0
        for x, y in tqdm(train_loader, desc="Train epoch {}".format(epoch)):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = model.compute_loss(x, y)
            breakdown = model.get_last_loss_breakdown()
            fs = model.get_last_filter_stats()
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable, float(args.grad_clip))
            optimizer.step()
            if warmup_seen < warmup_train_batches:
                warmup_seen += 1
                if warmup_seen == warmup_train_batches:
                    reset_cuda_peak_memory(device)
                    sync_if_cuda_device(device)
                    train_start = time.perf_counter()
                continue
            train_samples += int(x.shape[0])
            total_loss += float(loss.detach().cpu().item())
            # The loss item above has already synchronized this step. Move
            # diagnostics off-device now so an epoch does not retain every
            # batch's GPU tensors.
            if breakdown is not None:
                loss_breakdowns.append(detach_stats_to_cpu(breakdown))
            if fs is not None:
                train_filter_stats.append(detach_stats_to_cpu(fs))
            batches += 1
            if max_batches and max_batches > 0 and batches >= max_batches:
                break

        sync_if_cuda_device(device)
        train_seconds = time.perf_counter() - train_start
        if warmup_seen != warmup_train_batches:
            raise RuntimeError(
                "Profiling warmup batch count mismatch: "
                f"expected={warmup_train_batches} measured={warmup_seen}."
            )
        if max_batches and batches != max_batches:
            raise RuntimeError(
                "Profiling training batch count mismatch: "
                f"expected={max_batches} measured={batches}."
            )
        train_peak_memory = cuda_peak_memory_mib(device)
        if train_peak_memory["train_peak_memory_allocated_mib"] is not None:
            print(
                f"TRAIN_PEAK_MEM_MIB: "
                f"{train_peak_memory['train_peak_memory_allocated_mib']:.1f}"
            )
        val = evaluate(model, val_loader, device, args.seed)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / max(batches, 1),
            "train_batches": batches,
            "train_samples": int(train_samples),
            "train_seconds": float(train_seconds),
            "train_seconds_per_sample": float(train_seconds / max(train_samples, 1)),
            **train_peak_memory,
            "val": val,
        }
        loss_stats = summarize_stats(loss_breakdowns)
        if loss_stats:
            record["train_loss_breakdown_stats"] = loss_stats
        train_fs = summarize_stats(train_filter_stats)
        if train_fs:
            record["train_filter_stats"] = train_fs
        summary["history"].append(record)
        is_best = val["MSE"] < best_val_mse
        if is_best:
            best_val_mse = float(val["MSE"])
            best_epoch = epoch
        last_checkpoint_path = os.path.join(ckpt_dir, "last.pt")
        save_adapter_checkpoint(
            last_checkpoint_path,
            model,
            optimizer,
            epoch,
            best_val_mse,
            checkpoint_extra,
        )
        if is_best:
            # best.pt and last.pt contain the same payload on an improving
            # epoch. Serialize once, then make the identical file copy.
            shutil.copyfile(last_checkpoint_path, os.path.join(ckpt_dir, "best.pt"))
        summary["best_val_mse"] = best_val_mse
        summary["selection_metric"] = "validation_MSE"
        summary["best_epoch"] = best_epoch
        save_json(summary, os.path.join(result_dir, "train_summary.json"))
        print(
            "[Epoch {}] train_loss={:.6f} train_sec={:.3f} train_sec_per_sample={:.6f} val_MSE={:.6f} val_MAE={:.6f} val_RMSE={:.6f} best_val_MSE={:.6f}@{} metric_space={}".format(
                epoch,
                record["train_loss"],
                record["train_seconds"],
                record["train_seconds_per_sample"],
                val["MSE"],
                val["MAE"],
                val["RMSE"],
                best_val_mse,
                best_epoch,
                meta.get("scaling", {}).get("metric_space", "unknown"),
            )
        )
        patience = int(getattr(args, "patience", 0) or 0)
        if patience > 0 and (epoch - best_epoch) >= patience:
            summary["early_stop"] = {
                "stopped_epoch": epoch,
                "best_epoch": best_epoch,
                "patience": patience,
                "selection_metric": "validation_MSE",
            }
            save_json(summary, os.path.join(result_dir, "train_summary.json"))
            print(
                "[EarlyStop] stopped_epoch={} best_epoch={} patience={} best_val_MSE={:.6f}".format(
                    epoch,
                    best_epoch,
                    patience,
                    best_val_mse,
                )
            )
            break


if __name__ == "__main__":
    main()
