"""Protocol-compliant zero-shot Moirai-1.0-R-small evaluation on Solar.

Each Solar variable is evaluated independently, matching Moirai-1.0-R-small's
univariate forecasting interface.  Scores are global means over every test
window, forecast step, and variable in train-standardized space.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from uni2ts.model.moirai import MoiraiForecast, MoiraiModule


DATA_FILE = Path("Weathe/Solar.csv")
MODEL_FILE = Path(os.environ.get(
    "STOTHASH_MOIRAI_MODEL_DIR",
    Path(os.environ.get("STOTHASH_ABLATION_MODELS_ROOT", Path(__file__).resolve().parents[1] / "models")) / "moirai-1.0-R-small",
)).expanduser()
LOOKBACK = 256
PATCH_SIZE = 32
NUM_SAMPLES = 100


def window_starts(target_start: int, target_end: int, horizon: int) -> np.ndarray:
    """Starts whose full prediction target lies in [target_start, target_end)."""
    first = max(0, target_start - LOOKBACK)
    last = target_end - LOOKBACK - horizon
    if last < first:
        raise ValueError("Split is too short for the requested lookback and horizon")
    return np.arange(first, last + 1, dtype=np.int64)


def read_standardized_values(data_root: Path) -> tuple[np.ndarray, dict[str, int | str]]:
    path = data_root / DATA_FILE
    frame = pd.read_csv(path).iloc[:, 1:]
    raw = frame.apply(pd.to_numeric, errors="coerce").ffill().bfill().to_numpy(np.float32)
    if raw.ndim != 2 or not np.isfinite(raw).all():
        raise ValueError(f"Invalid numeric values in {path}")
    train_end = int(len(raw) * 0.7)
    validation_end = int(len(raw) * 0.8)
    mean = raw[:train_end].mean(axis=0, keepdims=True)
    std = raw[:train_end].std(axis=0, keepdims=True)
    values = ((raw - mean) / np.maximum(std, 1e-6)).astype(np.float32)
    return values, {
        "rows": int(len(raw)),
        "variables": int(raw.shape[1]),
        "train_end": train_end,
        "validation_end": validation_end,
        "test_end": int(len(raw)),
        "split": "70%/10%/20%",
        "scaler": "per-variable train-only mean/std",
        "metric_space": "standardized",
        "window_stride": 1,
    }


def build_model(horizon: int, device: torch.device) -> MoiraiForecast:
    module = MoiraiModule.from_pretrained(MODEL_FILE)
    return MoiraiForecast(
        module=module,
        prediction_length=horizon,
        context_length=LOOKBACK,
        patch_size=PATCH_SIZE,
        num_samples=NUM_SAMPLES,
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
    ).to(device).eval()


def evaluate(
    model: MoiraiForecast,
    values: np.ndarray,
    starts: np.ndarray,
    horizon: int,
    window_batch_size: int,
    device: torch.device,
    progress_every: int,
) -> dict[str, float | int]:
    """Stream global standardized MSE/MAE without retaining predictions."""
    variables = values.shape[1]
    squared_error = 0.0
    absolute_error = 0.0
    count = 0
    started = time.perf_counter()
    for batch_index, offset in enumerate(range(0, len(starts), window_batch_size), start=1):
        batch_starts = starts[offset : offset + window_batch_size]
        contexts = np.stack([values[s : s + LOOKBACK] for s in batch_starts])
        targets = np.stack([values[s + LOOKBACK : s + LOOKBACK + horizon] for s in batch_starts])
        flat_contexts = torch.from_numpy(contexts.transpose(0, 2, 1).reshape(-1, LOOKBACK, 1)).to(device)
        flat_targets = torch.from_numpy(targets.transpose(0, 2, 1).reshape(-1, horizon)).to(device)
        with torch.inference_mode():
            samples = model(
                past_target=flat_contexts,
                past_observed_target=torch.ones_like(flat_contexts, dtype=torch.bool),
                past_is_pad=torch.zeros(flat_contexts.shape[:2], dtype=torch.bool, device=device),
            )
            prediction = samples.median(dim=1).values
            difference = prediction - flat_targets
            squared_error += float(difference.square().sum().cpu())
            absolute_error += float(difference.abs().sum().cpu())
            count += difference.numel()
        if batch_index % progress_every == 0 or offset + len(batch_starts) == len(starts):
            elapsed = time.perf_counter() - started
            print(
                json.dumps(
                    {
                        "status": "progress",
                        "horizon": horizon,
                        "completed_windows": int(offset + len(batch_starts)),
                        "total_windows": int(len(starts)),
                        "elapsed_seconds": round(elapsed, 1),
                        "estimated_remaining_seconds": round(elapsed / (offset + len(batch_starts)) * (len(starts) - offset - len(batch_starts)), 1),
                    }
                ),
                flush=True,
            )
        del flat_contexts, flat_targets, samples, prediction, difference
    return {
        "MSE": squared_error / count,
        "MAE": absolute_error / count,
        "test_windows": int(len(starts)),
        "scored_values": int(count),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--horizons", type=int, nargs="+", default=[96, 192, 336, 720])
    parser.add_argument("--window-batch-size", type=int, default=4)
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args()
    if not MODEL_FILE.is_dir():
        raise FileNotFoundError(MODEL_FILE)
    if args.window_batch_size < 1:
        raise ValueError("--window-batch-size must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("This local Moirai run requires CUDA")

    values, data_meta = read_standardized_values(args.data_root)
    run_dir = args.output_root / "moirai_1.0_R_small_solar_L256_zeroshot"
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "method": "Moirai-1.0-R-small zero-shot",
        "checkpoint": str(MODEL_FILE),
        "data": str(args.data_root / DATA_FILE),
        "lookback": LOOKBACK,
        "patch_size": PATCH_SIZE,
        "num_samples": NUM_SAMPLES,
        "point_forecast": "sample median",
        "horizons": args.horizons,
        "window_batch_size": args.window_batch_size,
        "protocol": data_meta,
        "validation": "No validation-based selection: frozen zero-shot checkpoint.",
        "deviation": "None from the Solar TSLib-style 70/10/20 protocol; this is a frozen zero-shot baseline.",
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    device = torch.device("cuda")
    results: dict[str, dict[str, float | int]] = {}
    for horizon in args.horizons:
        torch.cuda.empty_cache()
        model = build_model(horizon, device)
        starts = window_starts(data_meta["validation_end"], data_meta["test_end"], horizon)
        print(json.dumps({"status": "started", "horizon": horizon, "test_windows": int(len(starts))}), flush=True)
        results[str(horizon)] = evaluate(
            model, values, starts, horizon, args.window_batch_size, device, args.progress_every
        )
        del model
        torch.cuda.empty_cache()

    summary = {
        "status": "complete",
        "method": "Moirai-1.0-R-small zero-shot",
        "metric_space": "standardized",
        "test_metrics": results,
        "config": config,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
