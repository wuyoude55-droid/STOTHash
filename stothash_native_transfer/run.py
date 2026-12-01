"""Train only STOTHash on native frozen Toto/TiRex; stream full-test metrics."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from bridge import HERE, MODELS, NativeSTOTHash, REFERENCE, reference_module

PROJECT = HERE.parent
DEFAULT_OUTPUT = PROJECT / "outputs" / "native_transfer"
DATA = Path(os.environ.get("TS_DATA_ROOT", PROJECT / "datasets")).expanduser().resolve()
TASKS = {
    "Solar": {"path": "Weathe/Solar.csv", "family": "weather", "horizon": 96, "batch": 4,
              "split": (.7, .1, .2)},
    "Electricity": {"path": "Weathe/electricity.csv", "family": "weather", "horizon": 96, "batch": 4,
                    "split": (.7, .1, .2)},
    "Weather2K": {"path": "Weathe/weather2k_t_float32.npy", "family": "weather", "horizon": 96,
                 "batch": 2, "split": (.7, .1, .2)},
    "PEMS08": {"path": "PEMS/PEMS08.npz", "family": "pems", "horizon": 12, "batch": 8,
               "split": (.6, .2, .2)},
}
PROTOCOL = {
    "reference": "manuscript Implementation Configuration and Chronos-2 STOTHash objective",
    "lookback": 256, "train_fraction": .05, "train_sampling": "uniform_over_train_windows",
    "train_stride": 1, "val_stride": 10, "test_stride": 1, "max_epochs": 15, "patience": 3,
    "optimizer": "AdamW", "learning_rate": 1e-4, "weight_decay": 1e-4, "grad_clip": 1.,
    "seed": 2024, "precision": "float32", "checkpoint_selection": "lowest validation MSE",
    "effective_batch": {name: t["batch"] for name, t in TASKS.items()},
    "physical_batch": "same as effective_batch", "activation_storage": "CPU, FP32 unchanged",
    "metric_space": "per-variable train-standardized MSE/MAE", "point_forecast": "native median",
    "native_interaction": "retained", "native_readout": "retained, all backbone weights frozen",
    "protocol_deviations": ["5% uniformly sampled training windows", "validation stride 10; standard protocol uses 1"],
    "execution_differences": [
        "User-requested validation stride 10 (2026-10-31); training/test stride remain 1",
        "8-GiB local GPU: torch.autograd.graph.save_on_cpu for saved training activations",
        "physical paper batch and batch-level hash regularizers/ranking normalization are retained",
        "native hidden dimensions, patch sizes and nine quantiles replace Chronos-2 interfaces",
        "TiRex uses its previously locked pad_context=False on Weather2K, True on other datasets",
        "no backbone fine-tuning, no learned replacement readout, no test-driven hyperparameter selection",
    ],
}


def now():
    from datetime import datetime
    return datetime.now().astimezone().isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


DEFAULT_EVAL_BATCH = {
    "Solar": 8,
    "Electricity": 4,
    "Weather2K": 4,
    "PEMS08": 8,
}


def make_loaders(dataset, eval_batch_size=None):
    from cached_data import loaders
    task = TASKS[dataset]
    eval_batch = eval_batch_size if eval_batch_size is not None else DEFAULT_EVAL_BATCH.get(dataset, 4)
    cache_manifest = Path(os.environ.get("STOTHASH_NATIVE_CACHE_MANIFEST", PROJECT / "data_cache" / "native" / "manifest.json"))
    return loaders(cache_manifest, dataset, task, eval_batch_size=eval_batch)


def make_model(backbone, dataset):
    model = NativeSTOTHash(backbone, TASKS[dataset]["horizon"])
    if backbone == "tirex":
        model.pad_context = dataset != "Weather2K"
    return model


def gradient_sum(parameters):
    return sum(float(p.grad.abs().sum()) for p in parameters if p.grad is not None)


def preflight(model, train_loader, output):
    model.eval()
    context, target = next(iter(train_loader))
    context, target = context.cuda(), target.cuda()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        with model.without_adapter():
            reference = model(context)
        adapted = model(context)
        difference = float((adapted - reference).abs().max())
        if not torch.allclose(adapted, reference, rtol=1e-4, atol=1e-5):
            raise RuntimeError(f"Zero-initialized adapter changes native forecasts: max_abs={difference}, reference_max={float(reference.abs().max())}")
        if model.backbone_name == "toto":
            data = {"target": context, "target_mask": torch.ones_like(context, dtype=torch.bool),
                    "series_ids": torch.zeros(context.shape[:-1], device=context.device, dtype=torch.long)}
            with model.without_adapter():
                public = model.backbone.forecast(data, horizon=model.horizon,
                                                decode_block_size=None, has_missing_values=False)
            public = public.permute(1, 2, 0, 3)
        else:
            from tirex2 import TimeseriesType
            with model.without_adapter():
                public = torch.stack(model.backbone.predict(
                    [TimeseriesType(target=row, past_covariates=None, future_covariates=None) for row in context],
                    prediction_length=model.horizon, pad_context=model.pad_context,
                ))
        api_difference = float((reference - public).abs().max())
        if not torch.allclose(reference, public.to(reference), rtol=1e-4, atol=1e-5):
            raise RuntimeError("Training bridge differs from the official prediction API")
    del reference, adapted, public
    model.train()
    optimizer = torch.optim.AdamW(model.spatial_encoder.parameters(), lr=1e-4, weight_decay=1e-4)
    loss, components = model.compute_loss(context, target)
    loss.backward()
    gate_gradient = gradient_sum(layer.residual_gate for layer in model.spatial_encoder.layers)
    if gate_gradient <= 0 or not torch.isfinite(loss):
        raise RuntimeError("Forecast loss does not reach residual gates")
    if any(p.grad is not None or p.requires_grad for p in model.backbone.parameters()):
        raise RuntimeError("Backbone unexpectedly trainable")
    torch.nn.utils.clip_grad_norm_(model.spatial_encoder.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    with torch.autograd.graph.save_on_cpu(pin_memory=False):
        prediction = model(context)
        forecast = model.forecasting_loss(context, target, prediction)
    forecast.backward()
    hash_forecast_gradient = gradient_sum(p for name, p in model.spatial_encoder.named_parameters()
                                         if "hash_encoder" in name)
    attention_gradient = gradient_sum(p for name, p in model.spatial_encoder.named_parameters()
                                     if "q_proj" in name or "v_proj" in name)
    if hash_forecast_gradient <= 0 or attention_gradient <= 0:
        raise RuntimeError("Missing forecast gradient through hash bias/attention")
    if any(p.grad is not None for p in model.backbone.parameters()):
        raise RuntimeError("Backbone received gradients")
    report = {
        "passed": True, "time": now(), "full_window_variables": context.shape[1],
        "physical_batch": context.shape[0], "activation_storage": "CPU, unchanged FP32 tensors",
        "zero_init_max_difference": difference, "official_api_max_difference": api_difference,
        "gate_gradient": gate_gradient, "forecast_to_hash_gradient": hash_forecast_gradient,
        "forecast_to_attention_gradient": attention_gradient, "backbone_gradients": False,
        "patch_shape": model.last_patch_shape, "loss_components": components,
        "peak_gpu_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "bridge_sha256": sha256(HERE / "bridge.py"), "runner_sha256": sha256(HERE / "run.py"),
        "note": "Diagnostic optimizer step only; not a paper-facing trained result",
    }
    atomic_json(output / "preflight.json", report)
    if (output / "preflight_error.json").exists():
        # Preserve the failed diagnostic as history instead of leaving a stale
        # error beside a subsequently successful check.
        os.replace(output / "preflight_error.json", output / "preflight_previous_error.json")
    print("PREFLIGHT_PASSED", json.dumps(report), flush=True)
    return report


def provenance(model, meta, args):
    root = MODELS / ("Toto2" if args.backbone == "toto" else "TiRex2")
    official_source = root / "source"
    source_files = list(HERE.glob("*.py")) + [REFERENCE / "modeling.py", REFERENCE / "base_modeling.py", REFERENCE / "data.py"]
    return {
        "protocol": PROTOCOL, "model": model.description(), "dataset": meta,
        "data_sha256": sha256(DATA / TASKS[args.dataset]["path"]),
        "bridge_source_sha256": {str(p): sha256(p) for p in source_files},
        "official_source_commit": subprocess.check_output(["git", "-C", str(official_source), "rev-parse", "HEAD"], text=True).strip(),
        "official_source_status": subprocess.check_output(["git", "-C", str(official_source), "status", "--porcelain"], text=True),
        "runtime": {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(), "local_execution": True},
        "seed": args.seed, "backbone": args.backbone, "dataset_name": args.dataset,
    }


def checkpoint(path, model, optimizer, state, origin):
    value = dict(state, adapter=model.spatial_encoder.state_dict(), optimizer=optimizer.state_dict(),
                 provenance=origin, torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                 numpy_rng=np.random.get_state(), python_rng=random.getstate())
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    os.replace(temp, path)


@torch.no_grad()
def evaluate(model, loader, output, stage, *, resume_key=None):
    model.eval()
    partial_path = output / (stage + "_partial.json")
    state = {"squared_error_sum": 0., "absolute_error_sum": 0., "elements": 0,
             "windows": 0, "batches": 0, "resume_key": resume_key}
    if resume_key is not None and partial_path.exists():
        saved = json.loads(partial_path.read_text(encoding="utf-8"))
        if saved["resume_key"] == resume_key:
            state = saved
    already = state["batches"]
    started = time.perf_counter()
    report_freq = max(1, min(50, len(loader) // 5))
    for index, (context, target) in enumerate(loader):
        if index < already:
            continue
        prediction = model(context.cuda())[:, :, model.median_index].cpu().double()
        error = prediction - target.double()
        state["squared_error_sum"] += float(error.square().sum())
        state["absolute_error_sum"] += float(error.abs().sum())
        state["elements"] += error.numel()
        state["windows"] += context.shape[0]
        state["batches"] = index + 1
        if (index + 1) % report_freq == 0 or (index + 1) == len(loader):
            atomic_json(partial_path, state)
            atomic_json(output / "status.json", {"state": "running", "stage": stage, "pid": os.getpid(),
                        "windows": state["windows"], "total_windows": len(loader.dataset),
                        "batch": index + 1, "total_batches": len(loader), "updated": now()})
            print(f"{stage.upper()} {state['windows']} / {len(loader.dataset)} windows ({index + 1}/{len(loader)} batches)", flush=True)
    if state["windows"] != len(loader.dataset):
        raise RuntimeError("Incomplete evaluation")
    atomic_json(partial_path, state)
    return {"MSE": state["squared_error_sum"] / state["elements"],
            "MAE": state["absolute_error_sum"] / state["elements"],
            "windows": state["windows"], "elements": state["elements"],
            "seconds_this_process": time.perf_counter() - started,
            "metric_space": "train_standardized", "complete": True}


def train(args, output, model, train_loader, val_loader, test_loader, meta):
    # Normalize tuples just as the manifest JSON does, so strict resume checks
    # compare the same representations.
    origin = json.loads(json.dumps(provenance(model, meta, args)))
    manifest = output / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text(encoding="utf-8"))
        for field in ("protocol", "model", "data_sha256", "bridge_source_sha256"):
            if old[field] != origin[field]:
                raise RuntimeError("Resume provenance changed: " + field)
    else:
        atomic_json(manifest, origin)
    if (output / "test.json").exists():
        print("ALREADY_COMPLETE", output, flush=True)
        return
    parameters = list(model.spatial_encoder.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=1e-4)
    history, best, best_epoch, first_epoch, skip_batches = [], float("inf"), 0, 1, 0
    restored = None
    if (output / "last.pt").exists():
        restored = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        model.spatial_encoder.load_state_dict(restored["adapter"])
        optimizer.load_state_dict(restored["optimizer"])
        history, best, best_epoch = restored["history"], restored["best"], restored["best_epoch"]
        first_epoch = restored["epoch"] + int(restored["epoch_finished"])
        skip_batches = 0 if restored["epoch_finished"] else restored["next_batch"]
    for epoch in range(first_epoch, PROTOCOL["max_epochs"] + 1):
        if (output / "train_complete.json").exists():
            break
        seed_all(args.seed + epoch)
        generator = torch.Generator().manual_seed(args.seed + epoch)
        train_loader.generator = generator
        train_loader.sampler.generator = generator
        model.train()
        loss_sum, batches = 0., 0
        if restored is not None and skip_batches:
            loss_sum, batches = restored["epoch_loss_sum"], restored["next_batch"]
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for index, (context, target) in enumerate(train_loader):
            if index < skip_batches:
                continue
            if restored is not None and skip_batches and index == skip_batches:
                torch.set_rng_state(restored["torch_rng"])
                torch.cuda.set_rng_state_all(restored["cuda_rng"])
                np.random.set_state(restored["numpy_rng"])
                random.setstate(restored["python_rng"])
            optimizer.zero_grad(set_to_none=True)
            # Preserve the actual batch-level objective, not an average of
            # per-window balance/decorrelation or per-window ranking ratios.
            loss, _ = model.compute_loss(context.cuda(), target.cuda())
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            batch_loss = float(loss.detach())
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            loss_sum += batch_loss
            batches += 1
            if batches % 10 == 0:
                status = {"state": "running", "stage": "train", "epoch": epoch, "batch": batches,
                          "batches_per_epoch": len(train_loader), "train_loss": loss_sum / batches,
                          "pid": os.getpid(), "updated": now(), "elapsed_seconds": time.perf_counter() - started}
                atomic_json(output / "status.json", status)
                print("TRAIN", json.dumps(status), flush=True)
            if batches % 100 == 0:
                checkpoint(output / "last.pt", model, optimizer,
                    dict(epoch=epoch, epoch_finished=False, next_batch=index + 1, epoch_loss_sum=loss_sum,
                         history=history, best=best, best_epoch=best_epoch), origin)
        skip_batches = 0
        restored = None
        train_seconds = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated() / 2**20
        val = evaluate(model, val_loader, output, "validation")
        if val["MSE"] < best:
            best, best_epoch = val["MSE"], epoch
            temp = output / "best.tmp"
            torch.save({"adapter": model.spatial_encoder.state_dict(), "epoch": epoch,
                        "validation": val, "provenance": origin}, temp)
            os.replace(temp, output / "best.pt")
        history.append({"epoch": epoch, "loss": loss_sum / batches, "updates": batches,
                        "train_seconds": train_seconds, "peak_gpu_MiB": peak, "validation": val})
        checkpoint(output / "last.pt", model, optimizer,
                   dict(epoch=epoch, epoch_finished=True, next_batch=0, epoch_loss_sum=0.,
                        history=history, best=best, best_epoch=best_epoch), origin)
        atomic_json(output / "history.json", history)
        print("EPOCH_COMPLETE", json.dumps(history[-1]), flush=True)
        if epoch - best_epoch >= PROTOCOL["patience"]:
            break
    atomic_json(output / "train_complete.json", {"best_epoch": best_epoch, "best_val_mse": best,
                "epochs": len(history), "updated": now()})
    selected = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
    model.spatial_encoder.load_state_dict(selected["adapter"])
    result = evaluate(model, test_loader, output, "test", resume_key=sha256(output / "best.pt"))
    result.update(backbone=args.backbone, dataset=args.dataset, horizon=TASKS[args.dataset]["horizon"],
                  train_fraction=.05, best_epoch=selected["epoch"], checkpoint="best.pt", time=now(),
                  protocol_deviations=PROTOCOL["protocol_deviations"])
    atomic_json(output / "test.json", result)
    atomic_json(output / "status.json", {"state": "completed", "stage": "test", "updated": now(), **result})
    print("TEST_COMPLETE", json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=("toto", "tirex"), required=True)
    parser.add_argument("--dataset", choices=tuple(TASKS), required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.seed != 2024:
        raise ValueError("This fixed campaign uses seed 2024")
    output = args.output / args.backbone / (args.dataset + "_H" + str(TASKS[args.dataset]["horizon"])) / "seed2024"
    output.mkdir(parents=True, exist_ok=True)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("Local CUDA required; no silent CPU fallback")
        torch.set_num_threads(4)
        seed_all(args.seed)
        train_loader, val_loader, test_loader, meta = make_loaders(args.dataset, eval_batch_size=args.eval_batch_size)
        atomic_json(output / "dataset.json", meta)
        print("DATASET", args.backbone, args.dataset, json.dumps(meta), flush=True)
        model = make_model(args.backbone, args.dataset)
        print("MODEL", json.dumps(model.description()), flush=True)
        if args.preflight:
            preflight(model, train_loader, output)
        else:
            train(args, output, model, train_loader, val_loader, test_loader, meta)
    except BaseException as error:
        atomic_json(output / ("preflight_error.json" if args.preflight else "error.json"),
                    {"error": str(error), "traceback": traceback.format_exc(), "time": now(), "pid": os.getpid()})
        raise


if __name__ == "__main__":
    main()
