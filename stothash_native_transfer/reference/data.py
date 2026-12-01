import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


def _find_project_root() -> Path:
    return Path(os.environ.get("TS_PROJECT_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()


def _default_data_root(project_root: Path) -> Path:
    if (project_root / "datasets").exists():
        return project_root / "datasets"
    if (project_root / "Datas").exists():
        return project_root / "Datas"
    return project_root / "datasets"


PROJECT_ROOT = _find_project_root()
DATA_ROOT = Path(os.environ.get("TS_DATA_ROOT", _default_data_root(PROJECT_ROOT))).expanduser().resolve()
RUN_ROOT = Path(__file__).resolve().parent / "runs"


def _entry(
    family: str,
    file_path: str,
    dataset: str,
    default_batch_size: int,
    default_train_stride: int,
    default_eval_stride: int,
    default_lookback_len: int,
    default_pred_len: int = 96,
    default_train_ratio: float = 0.7,
    default_val_ratio: float = 0.1,
    default_test_ratio: float = 0.2,
    split_mode: str = "ratio",
    skip_first_col: Any = True,
    sheet_name: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "family": family,
        "dataset": dataset,
        "data_path": str(DATA_ROOT / file_path),
        "output_root": str(RUN_ROOT / "{}_{}".format(family, dataset)),
        "default_batch_size": default_batch_size,
        "default_train_stride": default_train_stride,
        "default_eval_stride": default_eval_stride,
        "default_lookback_len": default_lookback_len,
        "default_pred_len": default_pred_len,
        "default_train_ratio": default_train_ratio,
        "default_val_ratio": default_val_ratio,
        "default_test_ratio": default_test_ratio,
        "split_mode": split_mode,
        "skip_first_col": skip_first_col,
        "sheet_name": sheet_name,
    }


DATASET_REGISTRY = {
    "stock": {
        "CSI300": _entry("stock", "Stocks_close/CSI300_close.xlsx", "CSI300", 16, 1, 1, 60, 48, sheet_name="log_returns"),
        "DJIA": _entry("stock", "Stocks_close/DJIA_close.xlsx", "DJIA", 16, 1, 1, 60, 48, sheet_name="log_returns"),
        "HSI": _entry("stock", "Stocks_close/HSI_close.xlsx", "HSI", 16, 1, 1, 60, 48, sheet_name="log_returns"),
        "NASDAQ100": _entry("stock", "Stocks_close/NASDAQ100_close.xlsx", "NASDAQ100", 16, 1, 1, 60, 48, sheet_name="log_returns"),
        "Nikkei225": _entry("stock", "Stocks_close/Nikkei225_close.xlsx", "Nikkei225", 16, 1, 1, 60, 48, sheet_name="log_returns"),
        "SP100": _entry("stock", "Stocks_close/SP100_close.xlsx", "SP100", 16, 1, 1, 60, 48, sheet_name="log_returns"),
    },
    "pems": {
        "PEMS03": _entry("pems", "PEMS_flow/PEMS03_feature0.xlsx", "PEMS03", 16, 1, 1, 96, 48, 0.6, 0.2, 0.2),
        "PEMS04": _entry("pems", "PEMS_flow/PEMS04_feature0.xlsx", "PEMS04", 16, 1, 1, 96, 48, 0.6, 0.2, 0.2),
        "PEMS07": _entry("pems", "PEMS_flow/PEMS07_feature0.xlsx", "PEMS07", 16, 1, 1, 96, 96, 0.6, 0.2, 0.2),
        "PEMS08": _entry("pems", "PEMS_flow/PEMS08_feature0.xlsx", "PEMS08", 16, 1, 1, 96, 48, 0.6, 0.2, 0.2),
    },
    "pems_csv": {
        "PEMS04": _entry("pems_csv", "PEMS/PEMS04.csv", "PEMS04", 16, 1, 1, 96, 48, 0.6, 0.2, 0.2, skip_first_col="auto"),
        "PEMS07": _entry("pems_csv", "PEMS/PEMS07.csv", "PEMS07", 16, 1, 1, 96, 96, 0.6, 0.2, 0.2, skip_first_col="auto"),
        "PEMS08": _entry("pems_csv", "PEMS/PEMS08.csv", "PEMS08", 16, 1, 1, 96, 48, 0.6, 0.2, 0.2, skip_first_col="auto"),
    },
    "ett": {
        "ETTh1": _entry("ett", "ETTDataset/ETDataset-main/ETT-small/ETTh1.csv", "ETTh1", 16, 1, 1, 96, 96, split_mode="ett_hour", skip_first_col="auto"),
        "ETTh2": _entry("ett", "ETTDataset/ETDataset-main/ETT-small/ETTh2.csv", "ETTh2", 16, 1, 1, 96, 96, split_mode="ett_hour", skip_first_col="auto"),
        "ETTm1": _entry("ett", "ETTDataset/ETDataset-main/ETT-small/ETTm1.csv", "ETTm1", 16, 1, 1, 96, 96, split_mode="ett_minute", skip_first_col="auto"),
        "ETTm2": _entry("ett", "ETTDataset/ETDataset-main/ETT-small/ETTm2.csv", "ETTm2", 16, 1, 1, 96, 96, split_mode="ett_minute", skip_first_col="auto"),
    },
    "weather": {
        "Weather": _entry("weather", "Weathe/weather.csv", "Weather", 16, 1, 1, 96, 96, skip_first_col="auto"),
        "Weather2K": _entry("weather", "Weathe/weather2k_t_float32.npy", "Weather2K", 8, 1, 1, 96, 96, skip_first_col=False),
        "Electricity": _entry("weather", "Weathe/electricity.csv", "Electricity", 16, 1, 1, 96, 96, skip_first_col="auto"),
        "Solar": _entry("weather", "Weathe/Solar.csv", "Solar", 16, 1, 1, 96, 96, skip_first_col="auto"),
    },
    "traffic": {
        "Traffic": _entry("traffic", "traffic/traffic.csv", "Traffic", 16, 1, 1, 96, 96, skip_first_col="auto"),
    },
}


def get_dataset_config(family: str, dataset: str) -> Dict[str, Any]:
    if family not in DATASET_REGISTRY:
        raise ValueError("Unknown family: {}. Available: {}".format(family, sorted(DATASET_REGISTRY)))
    if dataset not in DATASET_REGISTRY[family]:
        raise ValueError(
            "Unknown {} dataset: {}. Available: {}".format(
                family,
                dataset,
                sorted(DATASET_REGISTRY[family]),
            )
        )
    return dict(DATASET_REGISTRY[family][dataset])


def _read_xlsx_values(
    data_path: str,
    skip_first_col: bool = True,
    sheet_name: Optional[str] = None,
) -> np.ndarray:
    if not os.path.exists(data_path):
        raise FileNotFoundError("Data file not found: {}".format(data_path))
    df = pd.read_excel(data_path, sheet_name=sheet_name or 0, engine="openpyxl")
    if skip_first_col:
        if df.shape[1] < 2:
            raise ValueError("Expected time column plus value columns in {}".format(data_path))
        df = df.iloc[:, 1:].copy()
    df = df.apply(pd.to_numeric, errors="coerce").ffill().bfill()
    if int(df.isna().sum().sum()) > 0:
        raise ValueError("NaN values remain after coercion/fill: {}".format(data_path))
    arr = df.to_numpy(dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Invalid array shape {} from {}".format(arr.shape, data_path))
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values found in {}".format(data_path))
    return arr


def _resolve_skip_first_col(df: pd.DataFrame, skip_first_col: Any) -> bool:
    if isinstance(skip_first_col, str):
        if skip_first_col.lower() != "auto":
            raise ValueError("Unsupported skip_first_col value: {}".format(skip_first_col))
        first_name = str(df.columns[0]).strip().lower()
        if first_name in {"date", "time", "datetime", "timestamp", "index"} or first_name.startswith("unnamed"):
            return True
        first_numeric = pd.to_numeric(df.iloc[:, 0], errors="coerce")
        finite_ratio = float(first_numeric.notna().mean()) if len(first_numeric) else 0.0
        return finite_ratio < 0.8
    return bool(skip_first_col)


def _read_csv_values(data_path: str, skip_first_col: Any = True) -> np.ndarray:
    if not os.path.exists(data_path):
        raise FileNotFoundError("Data file not found: {}".format(data_path))
    df = pd.read_csv(data_path)
    if _resolve_skip_first_col(df, skip_first_col):
        if df.shape[1] < 2:
            raise ValueError("Expected time column plus value columns in {}".format(data_path))
        df = df.iloc[:, 1:].copy()
    df = df.apply(pd.to_numeric, errors="coerce").ffill().bfill()
    if int(df.isna().sum().sum()) > 0:
        raise ValueError("NaN values remain after coercion/fill: {}".format(data_path))
    arr = df.to_numpy(dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Invalid array shape {} from {}".format(arr.shape, data_path))
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values found in {}".format(data_path))
    return arr


def _read_numpy_values(data_path: str, suffix: str) -> np.ndarray:
    if not os.path.exists(data_path):
        raise FileNotFoundError("Data file not found: {}".format(data_path))
    if suffix == ".npy":
        arr = np.load(data_path, allow_pickle=False)
    else:
        with np.load(data_path, allow_pickle=False) as payload:
            if "data" not in payload:
                raise KeyError("Expected `data` array in {}".format(data_path))
            arr = payload["data"]
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Invalid array shape {} from {}".format(arr.shape, data_path))
    arr = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values found in {}".format(data_path))
    return arr


def load_matrix(
    family: str,
    data_path: str,
    skip_first_col: Any = True,
    sheet_name: Optional[str] = None,
) -> np.ndarray:
    suffix = os.path.splitext(data_path)[1].lower()
    if suffix == ".xlsx":
        return _read_xlsx_values(
            data_path,
            skip_first_col=bool(skip_first_col),
            sheet_name=sheet_name,
        )
    if suffix == ".csv":
        return _read_csv_values(data_path, skip_first_col=skip_first_col)
    if suffix in {".npy", ".npz"}:
        return _read_numpy_values(data_path, suffix)
    raise ValueError("{} expects .xlsx, .csv, .npy, or .npz, got {}".format(family, data_path))


def get_time_splits(total_len: int, train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[int, int]:
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0, got {}".format(ratio_sum))
    train_end = int(total_len * train_ratio)
    val_end = int(total_len * (train_ratio + val_ratio))
    return train_end, val_end


def get_split_boundaries(
    total_len: int,
    lookback_len: int,
    split_mode: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[int, int, int, str]:
    if split_mode == "ratio":
        train_end, val_end = get_time_splits(total_len, train_ratio, val_ratio, test_ratio)
        return train_end, val_end, total_len, "tslib_target_split_with_lookback_overlap"

    if split_mode == "ett_hour":
        unit = 30 * 24
        split_semantics = "tslib_fixed_12_4_4_months_hourly_with_lookback_overlap"
    elif split_mode == "ett_minute":
        unit = 30 * 24 * 4
        split_semantics = "tslib_fixed_12_4_4_months_15min_with_lookback_overlap"
    else:
        raise ValueError("Unsupported split_mode: {}".format(split_mode))

    train_end = 12 * unit
    val_end = train_end + 4 * unit
    test_end = val_end + 4 * unit
    if total_len < test_end:
        raise ValueError(
            "Dataset length {} is shorter than required {} for {}".format(
                total_len,
                test_end,
                split_mode,
            )
        )
    if train_end <= lookback_len:
        raise ValueError("Train split too short for lookback_len={}".format(lookback_len))
    return train_end, val_end, test_end, split_semantics


def fit_train_scaler(data: np.ndarray, train_end: int, std_floor: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    if train_end <= 0:
        raise ValueError("train_end must be positive to fit train-only scaler")
    train_values = data[:train_end]
    mean = train_values.mean(axis=0, keepdims=True).astype(np.float32)
    std = train_values.std(axis=0, keepdims=True).astype(np.float32)
    std = np.where(std > std_floor, std, 1.0).astype(np.float32)
    return mean, std


def build_contained_starts(start_idx: int, end_idx: int, lookback_len: int, pred_len: int, stride: int) -> List[int]:
    max_start = end_idx - lookback_len - pred_len
    if max_start < start_idx:
        return []
    return list(range(start_idx, max_start + 1, stride))


def build_target_split_starts(
    target_start_idx: int,
    target_end_idx: int,
    lookback_len: int,
    pred_len: int,
    stride: int,
) -> List[int]:
    first_start = max(0, target_start_idx - lookback_len)
    last_start = target_end_idx - lookback_len - pred_len
    if last_start < first_start:
        return []
    return list(range(first_start, last_start + 1, stride))


class MultivarWindowDataset(Dataset):
    def __init__(self, data: np.ndarray, lookback_len: int, pred_len: int, starts: List[int]) -> None:
        self.data = data
        self.lookback_len = int(lookback_len)
        self.pred_len = int(pred_len)
        self.indices = list(starts)
        if self.lookback_len <= 0 or self.pred_len <= 0:
            raise ValueError("lookback_len and pred_len must be positive")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        start = self.indices[idx]
        x = self.data[start : start + self.lookback_len]
        y = self.data[start + self.lookback_len : start + self.lookback_len + self.pred_len]
        # The backing matrix is already float32.  from_numpy avoids making a
        # per-window copy here; DataLoader's collate step still materializes
        # the exact same contiguous batch tensors.
        return torch.from_numpy(x.T), torch.from_numpy(y.T)


def create_dataloaders(
    family: str,
    data_path: str,
    lookback_len: int,
    pred_len: int,
    batch_size: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    train_stride: int,
    eval_stride: int,
    num_workers: int,
    eval_batch_size: Optional[int] = None,
    train_fraction: float = 1.0,
    max_batches: Optional[int] = None,
    max_val_windows: Optional[int] = None,
    max_test_windows: Optional[int] = None,
    val_stride: Optional[int] = None,
    test_stride: Optional[int] = None,
    scale: bool = True,
    scaler_std_floor: float = 1e-8,
    split_mode: str = "ratio",
    skip_first_col: Any = True,
    sheet_name: Optional[str] = None,
):
    val_stride = eval_stride if val_stride is None else int(val_stride)
    test_stride = eval_stride if test_stride is None else int(test_stride)
    eval_batch_size = batch_size if eval_batch_size is None else int(eval_batch_size)
    if train_stride <= 0 or eval_stride <= 0 or val_stride <= 0 or test_stride <= 0:
        raise ValueError("train_stride/eval_stride/val_stride/test_stride must be positive")
    if batch_size <= 0 or eval_batch_size <= 0:
        raise ValueError("batch_size/eval_batch_size must be positive")
    data = load_matrix(
        family,
        data_path,
        skip_first_col=skip_first_col,
        sheet_name=sheet_name,
    )
    total_len, num_variables = data.shape
    train_end, val_end, test_end, split_semantics = get_split_boundaries(
        total_len,
        lookback_len,
        split_mode,
        train_ratio,
        val_ratio,
        test_ratio,
    )
    scaler_mean = None
    scaler_std = None
    if scale:
        scaler_mean, scaler_std = fit_train_scaler(data, train_end, scaler_std_floor)
        data = ((data - scaler_mean) / scaler_std).astype(np.float32)

    train_starts_full = build_contained_starts(0, train_end, lookback_len, pred_len, train_stride)
    train_starts = train_starts_full
    train_fraction = float(train_fraction)
    if not (0.0 < train_fraction <= 1.0):
        raise ValueError("train_fraction must be in (0, 1], got {}".format(train_fraction))
    if train_fraction < 1.0 and len(train_starts_full) > 0:
        sample_count = max(1, int(round(len(train_starts_full) * train_fraction)))
        sample_count = min(sample_count, len(train_starts_full))
        sample_idx = np.linspace(0, len(train_starts_full) - 1, sample_count, dtype=np.int64)
        train_starts = [train_starts_full[int(i)] for i in sample_idx]
    val_starts = build_target_split_starts(train_end, val_end, lookback_len, pred_len, val_stride)
    test_starts = build_target_split_starts(val_end, test_end, lookback_len, pred_len, test_stride)
    if max_val_windows is not None and int(max_val_windows) > 0:
        val_starts = val_starts[: int(max_val_windows)]
    if max_test_windows is not None and int(max_test_windows) > 0:
        test_starts = test_starts[: int(max_test_windows)]

    train_set = MultivarWindowDataset(data, lookback_len, pred_len, train_starts)
    val_set = MultivarWindowDataset(data, lookback_len, pred_len, val_starts)
    test_set = MultivarWindowDataset(data, lookback_len, pred_len, test_starts)

    pin_memory = torch.cuda.is_available()
    worker_options = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=len(train_set) > 0,
        drop_last=False,
        **worker_options,
    )
    val_loader = DataLoader(val_set, batch_size=eval_batch_size, shuffle=False, **worker_options)
    test_loader = DataLoader(test_set, batch_size=eval_batch_size, shuffle=False, **worker_options)

    meta = {
        "family": family,
        "data_path": data_path,
        "total_len": int(total_len),
        "num_variables": int(num_variables),
        "train_end": int(train_end),
        "val_end": int(val_end),
        "test_end": int(test_end),
        "split_mode": split_mode,
        "skip_first_col": skip_first_col,
        "sheet_name": sheet_name,
        "train_windows_full": int(len(train_starts_full)),
        "train_windows": int(len(train_set)),
        "train_batch_size": int(batch_size),
        "eval_batch_size": int(eval_batch_size),
        "train_fraction": float(train_fraction),
        "max_batches": int(max_batches or 0),
        "max_val_windows": int(max_val_windows or 0),
        "max_test_windows": int(max_test_windows or 0),
        "train_sampling": "uniform_over_train_windows" if train_fraction < 1.0 else "full",
        "val_windows": int(len(val_set)),
        "test_windows": int(len(test_set)),
        "train_stride": int(train_stride),
        "eval_stride": int(eval_stride),
        "val_stride": int(val_stride),
        "test_stride": int(test_stride),
        "num_workers": int(num_workers),
        "pin_memory": bool(pin_memory),
        "persistent_workers": False,
        "train_window_starts_head": [int(x) for x in train_starts[:5]],
        "val_window_starts_head": [int(x) for x in val_starts[:5]],
        "test_window_starts_head": [int(x) for x in test_starts[:5]],
        "split_semantics": split_semantics,
        "scaling": {
            "enabled": bool(scale),
            "fit_split": "train",
            "axis": "per_variable_over_train_time_points",
            "std_floor": float(scaler_std_floor),
            "metric_space": "train_standardized" if scale else "raw",
            "mean_head": (
                [float(x) for x in scaler_mean.reshape(-1)[:5]]
                if scaler_mean is not None
                else []
            ),
            "std_head": (
                [float(x) for x in scaler_std.reshape(-1)[:5]]
                if scaler_std is not None
                else []
            ),
        },
    }
    deviations = []
    for name, value in (("train_stride", train_stride), ("val_stride", val_stride), ("test_stride", test_stride)):
        if value != 1:
            deviations.append(f"{name}={value}; standard protocol uses 1")
    if train_fraction != 1.0:
        deviations.append(f"train_fraction={train_fraction}; reduced training-window sample")
    for name, value in (("max_batches", max_batches), ("max_val_windows", max_val_windows), ("max_test_windows", max_test_windows)):
        if value and int(value) > 0:
            deviations.append(f"{name}={value}; truncated diagnostic run")
    expected_split = (0.6, 0.2, 0.2) if family in {"pems", "pems_csv"} else (0.7, 0.1, 0.2)
    if split_mode == "ratio" and any(abs(a - b) > 1e-6 for a, b in zip((train_ratio, val_ratio, test_ratio), expected_split)):
        deviations.append(f"split={(train_ratio, val_ratio, test_ratio)}; expected {expected_split}")
    if not scale:
        deviations.append("scaling disabled; metrics are in raw space")
    meta["protocol_deviations"] = deviations
    return train_loader, val_loader, test_loader, meta
