import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    if path:
        Path(path).mkdir(parents=True, exist_ok=True)


def save_json(payload: Dict[str, Any], path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def compute_metrics(y_true: torch.Tensor, y_pred: torch.Tensor) -> Dict[str, float]:
    eps = 1e-8
    diff = y_pred - y_true
    mse = torch.mean(diff * diff).item()
    mae = torch.mean(torch.abs(diff)).item()
    rmse = torch.sqrt(torch.tensor(mse, device=diff.device)).item()
    denom = (torch.abs(y_true) + torch.abs(y_pred)).clamp_min(eps)
    smape = torch.mean(2.0 * torch.abs(diff) / denom).item() * 100.0
    return {"MSE": mse, "MAE": mae, "RMSE": rmse, "sMAPE": smape}


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    official = sum(p.numel() for n, p in model.named_parameters() if n.startswith("chronos2."))
    adapter = total - official
    return {
        "total": int(total),
        "official": int(official),
        "adapter": int(adapter),
        "trainable": int(trainable),
    }


def save_adapter_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    best_val_metric: float,
    extra: Dict[str, Any],
) -> None:
    ensure_dir(os.path.dirname(path))
    model_config = extra.get("model_config") or {}
    payload = {
        "adapter_state_dict": model.adapter_state_dict(),
        "epoch": int(epoch),
        "best_val_metric": float(best_val_metric),
        "best_val_mse": float(best_val_metric),
        "extra": extra,
        "checkpoint_semantics": "adapter_only_no_official_chronos2_weights",
        "cross_mode": model_config.get("cross_mode"),
        "metric_scope": extra.get("metric_scope", "all_variables_avg"),
        "train_script_version": extra.get("train_script_version"),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)


def load_adapter_checkpoint(path: str, device: torch.device) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError("Checkpoint not found: {}".format(path))
    ckpt = torch.load(path, map_location=device)
    if "adapter_state_dict" not in ckpt:
        raise KeyError(
            "Expected adapter-only checkpoint with `adapter_state_dict`: {}".format(path)
        )
    return ckpt

