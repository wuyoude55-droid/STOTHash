"""Official CoRA loading point and its explicit backbone contract.

CoRA is not a generic hidden-state post-processor.  Its Plugin calls
``backbone.forcast_for_plugin`` and ``backbone.model.denorm_for_plugin`` and owns
its prediction head.  Each backbone therefore needs a small CoRA proxy instead
of sharing the V3 bridge.
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

from ..paths import CORA_ROOT, require_directory


def load_official_plugin_class():
    root = require_directory(CORA_ROOT, "CoRA source")
    source = root / "official_cora" / "plugin.py"
    if not source.is_file():
        source = root / "ts_benchmark" / "plugin" / "plugin.py"
    if not source.is_file():
        raise FileNotFoundError(f"CoRA Plugin implementation not found under {root}")
    module_name = "ablation_official_cora_plugin"
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached.Plugin
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import official CoRA plugin from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.Plugin


def build_official_cora_plugin(backbone_proxy: Any, configs: Any):
    """Build the unmodified official Plugin once a backbone-specific proxy exists."""
    return load_official_plugin_class()(backbone=backbone_proxy, configs=configs)
