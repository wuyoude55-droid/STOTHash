"""Portable locations for optional backbone and comparison implementations."""
import os
from pathlib import Path

ABLATION_ROOT = Path(__file__).resolve().parents[2]
RELEASE_ROOT = ABLATION_ROOT.parent
AAAI_ROOT = RELEASE_ROOT  # compatibility for external consumers
VENDOR_ROOT = RELEASE_ROOT / "external"
MODELS_ROOT = Path(os.environ.get("STOTHASH_ABLATION_MODELS_ROOT", ABLATION_ROOT / "models")).expanduser()
CHRONOS_V3_ROOT = RELEASE_ROOT / "chronos-2" / "chronos_spatial_v3"
CORA_ROOT = Path(os.environ.get("STOTHASH_CORA_ROOT", VENDOR_ROOT / "CoRA")).expanduser()
ADAPTS_ROOT = Path(os.environ.get("STOTHASH_ADAPTS_ROOT", VENDOR_ROOT / "AdaPTS")).expanduser()


def require_directory(path: Path, label: str) -> Path:
    if not path.is_dir():
        raise FileNotFoundError(f"{label} was not found: {path}. See the release README for setup.")
    return path
