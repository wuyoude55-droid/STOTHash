"""Train one CoRA model at the longest requested horizon and score prefixes."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ablation.backbones import (
    CoRAForecastModel,
    MoiraiBridge,
    MoiraiCoRAProxy,
    SundialBridge,
    SundialCoRAProxy,
    TimesFM25Bridge,
    TimesFMCoRAProxy,
)


DATASETS = {
    "csi": {
        "file": "Stocks_close/CSI300_close.xlsx", "sheet": "log_returns", "skip_first": True,
        "horizons": [24, 36, 48, 60], "train_stride": 1,
    },
    "solar": {
        "file": "Weathe/Solar.csv", "sheet": None, "skip_first": True,
        "horizons": [96, 192, 336, 720], "train_stride": 1,
    },
    "weather2k": {
        "file": "Weathe/weather2k_t_timebridge.csv.gz", "sheet": None, "skip_first": True,
        "horizons": [12, 24, 48, 96], "train_stride": 2,
    },
    "electricity": {
        "file": "Weathe/electricity.csv", "sheet": None, "skip_first": True,
        "horizons": [96, 192, 336, 720], "train_stride": 1,
    },
}


class Windows(Dataset):
    def __init__(self, values: np.ndarray, starts: list[int], lookback: int, horizon: int) -> None:
        self.values, self.starts, self.lookback, self.horizon = values, starts, lookback, horizon

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int):
        start = self.starts[index]
        context = self.values[start : start + self.lookback].T.copy()
        target = self.values[start + self.lookback : start + self.lookback + self.horizon].T.copy()
        return torch.from_numpy(context), torch.from_numpy(target)


def starts_for_target(target_start: int, target_end: int, lookback: int, horizon: int, stride: int) -> list[int]:
    first, last = max(0, target_start - lookback), target_end - lookback - horizon
    return list(range(first, last + 1, stride)) if last >= first else []


def read_values(spec: dict, data_root: Path) -> np.ndarray:
    path = data_root / spec["file"]
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_excel(path, sheet_name=spec["sheet"], engine="openpyxl") if spec["sheet"] else pd.read_csv(path)
    if spec["skip_first"]:
        frame = frame.iloc[:, 1:]
    values = frame.apply(pd.to_numeric, errors="coerce").ffill().bfill().to_numpy(dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"Invalid values in {path}")
    return values


def make_loaders(spec: dict, data_root: Path, lookback: int, horizon: int, batch_size: int):
    raw = read_values(spec, data_root)
    train_end, val_end = int(len(raw) * 0.7), int(len(raw) * 0.8)
    mean, std = raw[:train_end].mean(0, keepdims=True), raw[:train_end].std(0, keepdims=True)
    values = ((raw - mean) / np.maximum(std, 1e-8)).astype(np.float32)
    train_last = train_end - lookback - horizon
    train_starts = list(range(0, train_last + 1, spec["train_stride"])) if train_last >= 0 else []
    val_starts = starts_for_target(train_end, val_end, lookback, horizon, 10)
    test_starts = starts_for_target(val_end, len(values), lookback, horizon, 1)
    if not train_starts or not val_starts or not test_starts:
        raise RuntimeError("One split has no valid windows")
    make = lambda starts, shuffle: DataLoader(Windows(values, starts, lookback, horizon), batch_size=batch_size, shuffle=shuffle, num_workers=0)
    meta = {
        "total_length": int(len(values)), "num_variables": int(values.shape[1]),
        "train_end": train_end, "val_end": val_end, "train_windows": len(train_starts),
        "val_windows": len(val_starts), "test_windows": len(test_starts),
        "train_stride": spec["train_stride"], "val_stride": 10, "test_stride": 1,
        "scaler": "per-variable train-only mean/std", "metric_space": "standardized",
    }
    return make(train_starts, True), make(val_starts, False), make(test_starts, False), meta


def build_model(name: str, num_variables: int, lookback: int, device: torch.device):
    plugin_config = SimpleNamespace(
        enc_in=num_variables, horizon=96, seq_len=lookback,
        plugin=SimpleNamespace(plugin_dim={"moirai": 384, "timesfm": 1280, "sundial": 768}[name], dropout=0.2, head_dropout=0.1, num_before=3, num_after=4, beta=0.2, contrastive_row_chunk_size=64),
    )
    if name == "moirai":
        bridge = MoiraiBridge.from_local_pretrained(context_length=lookback, horizon=96, patch_size=32)
        proxy = MoiraiCoRAProxy(bridge)
    elif name == "timesfm":
        bridge = TimesFM25Bridge.from_local_pretrained()
        proxy = TimesFMCoRAProxy(bridge, lookback_len=lookback)
    elif name == "sundial":
        bridge = SundialBridge.from_local_pretrained()
        proxy = SundialCoRAProxy(bridge, lookback_len=lookback)
    else:
        raise ValueError(name)
    return CoRAForecastModel(proxy, plugin_config, alpha=0.5).to(device)


def metrics(model, loader, device: torch.device, horizons: list[int]):
    model.eval()
    totals = {h: [0.0, 0.0, 0] for h in horizons}
    longest = max(horizons)
    with torch.inference_mode():
        for context, target in loader:
            prediction = model.predict(context.to(device), longest)
            target = target.to(device)
            for horizon in horizons:
                diff = prediction[..., :horizon] - target[..., :horizon]
                totals[horizon][0] += float(diff.square().sum())
                totals[horizon][1] += float(diff.abs().sum())
                totals[horizon][2] += diff.numel()
    return {str(h): {"MSE": mse / count, "MAE": mae / count} for h, (mse, mae, count) in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["moirai", "timesfm", "sundial"], required=True)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec, lookback = DATASETS[args.dataset], 256
    horizons, longest = spec["horizons"], max(spec["horizons"])
    train_loader, val_loader, test_loader, data_meta = make_loaders(spec, args.data_root, lookback, longest, args.batch_size)
    model = build_model(args.model, data_meta["num_variables"], lookback, device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate)
    run_dir = args.output_root / f"{args.model}_{args.dataset}_L{lookback}_H{longest}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(json.dumps({"model": args.model, "dataset": args.dataset, "lookback": lookback, "train_horizon": longest, "reported_prefix_horizons": horizons, "epochs": args.epochs, "patience": args.patience, "data": data_meta, "deviation": "Train only at the longest horizon; shorter-horizon MSE/MAE use prefixes of the same longest-horizon forecast."}, indent=2), encoding="utf-8")
    config_path = run_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    deviations = ["validation stride 10; standard protocol uses 1", "single longest-horizon training with prefix evaluation"]
    if spec["train_stride"] != 1:
        deviations.append(f"training stride {spec['train_stride']}; standard protocol uses 1")
    config["protocol_deviations"] = deviations
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    best, best_epoch, stale = float("inf"), 0, 0
    history = []
    checkpoint = run_dir / "best_adapter.pt"
    for epoch in range(1, args.epochs + 1):
        model.train(); train_loss = 0.0; train_count = 0
        for context, target in train_loader:
            context, target = context.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model.compute_loss(context, target)
            loss.backward(); optimizer.step()
            train_loss += float(loss.detach()) * target.numel(); train_count += target.numel()
        validation = metrics(model, val_loader, device, [longest])[str(longest)]
        record = {"epoch": epoch, "train_objective": train_loss / train_count, "validation": validation}
        history.append(record); print(json.dumps(record), flush=True)
        if validation["MSE"] < best:
            best, best_epoch, stale = validation["MSE"], epoch, 0
            torch.save({"adapter_state_dict": model.adapter_state_dict(), "epoch": epoch, "validation_mse": best}, checkpoint)
        else:
            stale += 1
            if stale >= args.patience: break
    model.load_adapter_state_dict(torch.load(checkpoint, map_location=device)["adapter_state_dict"])
    summary = {"status": "complete", "best_epoch": best_epoch, "best_validation_mse": best, "test_prefix_metrics": metrics(model, test_loader, device, horizons), "history": history, "metric_space": "standardized", "selection_metric": "validation MSE at longest horizon", "deviation": "Short horizons are direct prefixes of one longest-horizon forecast, not independently trained models."}
    summary["protocol_deviations"] = deviations
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
