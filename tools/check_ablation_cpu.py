"""Execute the existing ablation CPU assertions without a pytest dependency."""
import importlib.util
import sys
from pathlib import Path

sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[1]
path = root / "Ablation/tests/test_protocol_and_adapters.py"
spec = importlib.util.spec_from_file_location("release_ablation_cpu_tests", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
checks = sorted(name for name in vars(module) if name.startswith("test_") and callable(getattr(module, name)))
if not checks:
    raise RuntimeError("No ablation CPU tests found")
for name in checks:
    getattr(module, name)()
    print("PASS", name)
print(f"Passed {len(checks)} ablation CPU checks")
