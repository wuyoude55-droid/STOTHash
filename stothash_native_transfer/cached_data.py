"""Use the already audited Chronos-loader/scaler cache in both Python runtimes."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


class Windows(Dataset):
    def __init__(self, data, starts, horizon):
        self.data = data
        self.indices = list(starts)
        self.horizon = horizon

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        start = self.indices[index]
        # The audited mmap is read-only. Copies protect it from tensor writes.
        context = self.data[start:start + 256].T.copy()
        target = self.data[start + 256:start + 256 + self.horizon].T.copy()
        return torch.from_numpy(context), torch.from_numpy(target)


def loaders(cache_manifest, dataset, task, eval_batch_size=None):
    manifest = json.loads(Path(cache_manifest).read_text(encoding="utf-8"))
    if manifest["scaling"] != "existing_train_only_per_variable_float32_std_ddof0":
        raise RuntimeError("Unknown cache normalization")
    info = manifest["datasets"][dataset]
    if tuple(info["split_ratios"]) != tuple(task["split"]):
        raise RuntimeError("Dataset split differs from the locked task protocol")
    for path_key, hash_key in (("data_path", "data_sha256"), ("cache_path", "cache_sha256"),
                               ("scaler_path", "scaler_sha256")):
        if sha256(info[path_key]) != info[hash_key]:
            raise RuntimeError(f"Audited input changed: {dataset}/{path_key}")
    data = np.load(info["cache_path"], mmap_mode="r", allow_pickle=False)
    if data.dtype != np.float32 or list(data.shape) != info["shape"]:
        raise RuntimeError("Invalid standardized cache shape/dtype")
    train_end, val_end, test_end = (info["train_end_exclusive"], info["validation_end_exclusive"],
                                  info["test_end_exclusive"])
    horizon = task["horizon"]
    full = list(range(0, train_end - 256 - horizon + 1))
    count = min(len(full), max(1, round(len(full) * .05)))
    train_starts = [full[i] for i in np.linspace(0, len(full) - 1, count, dtype=np.int64)]
    val_starts = list(range(train_end - 256, val_end - 256 - horizon + 1, 10))
    test_starts = list(range(val_end - 256, test_end - 256 - horizon + 1))
    if len(test_starts) != info["test_windows"][str(horizon)]:
        raise RuntimeError("Full-test window count differs from the audited baseline")
    train, val, test = (Windows(data, starts, horizon) for starts in (train_starts, val_starts, test_starts))
    eval_batch = int(eval_batch_size) if eval_batch_size is not None else int(task.get("eval_batch", 1))
    options = {"num_workers": 0, "pin_memory": True}
    meta = {
        "family": task["family"], "data_path": info["data_path"], "total_len": data.shape[0],
        "num_variables": data.shape[1], "train_end": train_end, "val_end": val_end, "test_end": test_end,
        "split_mode": "ratio", "train_windows_full": len(full), "train_windows": len(train),
        "train_batch_size": task["batch"], "eval_batch_size": eval_batch, "train_fraction": .05,
        "train_sampling": "uniform_over_train_windows", "val_windows": len(val), "test_windows": len(test),
        "train_stride": 1, "val_stride": 10, "test_stride": 1,
        "train_window_starts_head": train_starts[:5], "val_window_starts_head": val_starts[:5],
        "test_window_starts_head": test_starts[:5], "split_semantics": "tslib_target_split_with_lookback_overlap",
        "scaling": {"fit_split": "train", "metric_space": "train_standardized",
                    "mean_head": info["mean_head"], "std_head": info["std_head"]},
        "audited_cache": {"path": info["cache_path"], "sha256": info["cache_sha256"],
                          "scaler_sha256": info["scaler_sha256"], "loader": manifest["loader"]},
    }
    return (DataLoader(train, batch_size=task["batch"], shuffle=True, **options),
            DataLoader(val, batch_size=eval_batch, shuffle=False, **options),
            DataLoader(test, batch_size=eval_batch, shuffle=False, **options), meta)
