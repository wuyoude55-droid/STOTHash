"""Build the train-standardized, hash-checked cache used by native transfer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bridge import REFERENCE, reference_module
from cached_data import sha256
from run import TASKS


def prepare(data_root: Path, output: Path, datasets: list[str]) -> Path:
    data = reference_module("native_transfer_cache_data", "data.py")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Use a new cache directory: {manifest_path}")
    manifest = {
        "scaling": "existing_train_only_per_variable_float32_std_ddof0",
        "loader": {"source": "reference/data.py", "sha256": sha256(REFERENCE / "data.py")},
        "datasets": {},
    }
    for name in datasets:
        task = TASKS[name]
        path = (data_root / task["path"]).resolve()
        spec = data.get_dataset_config(task["family"], name)
        raw = data.load_matrix(task["family"], str(path), skip_first_col=spec["skip_first_col"])
        train_end, val_end, test_end, _ = data.get_split_boundaries(
            len(raw), 256, "ratio", *task["split"]
        )
        mean, std = data.fit_train_scaler(raw, train_end)
        cache_path = (output / f"{name}.npy").resolve()
        scaler_path = (output / f"{name}_scaler.npz").resolve()
        if cache_path.exists() or scaler_path.exists():
            raise FileExistsError(f"Refusing to overwrite cache for {name}")
        np.save(cache_path, ((raw - mean) / std).astype(np.float32), allow_pickle=False)
        np.savez(scaler_path, mean=mean, std=std)
        manifest["datasets"][name] = {
            "data_path": str(path), "data_sha256": sha256(path),
            "cache_path": str(cache_path), "cache_sha256": sha256(cache_path),
            "scaler_path": str(scaler_path), "scaler_sha256": sha256(scaler_path),
            "shape": list(raw.shape), "split_ratios": list(task["split"]),
            "train_end_exclusive": train_end, "validation_end_exclusive": val_end,
            "test_end_exclusive": test_end,
            "test_windows": {str(task["horizon"]): len(data.build_target_split_starts(
                val_end, test_end, 256, task["horizon"], 1))},
            "mean_head": mean.reshape(-1)[:5].tolist(),
            "std_head": std.reshape(-1)[:5].tolist(),
        }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "data_cache/native")
    parser.add_argument("--datasets", nargs="+", choices=list(TASKS), default=list(TASKS))
    args = parser.parse_args()
    print(prepare(args.data_root, args.output, args.datasets))


if __name__ == "__main__":
    main()
