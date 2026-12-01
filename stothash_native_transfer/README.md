# Native Toto 2.0 / TiRex-2 transfer

`bridge.py` inserts STOTHash before each frozen native readout. `run.py` runs
preflight checks or adapter training followed by full test evaluation. Native
Toto/TiRex sources, model snapshots and their runtimes must be supplied separately.
See the [root README](../README.md) for the expected layout and commands.

The self-contained `reference/` preserves the original transfer-specific
STOTHash core: two OTSA layers, K=4, 128-bit codes, zero-initialized residual
gates, OT/ranking weights 0.4/0.1, and balance/quantization/decorrelation weights
0.1/0.1/0.01. This differs from the main four-way module-ablation configuration.
Portability edits affect resource lookup and protocol reporting; the numerical
adapter configuration and training schedule are preserved.

The locked matrix is Solar/Electricity/Weather2K at H=96 and PEMS08 at H=12,
L=256, seed 2024, maximum 15 epochs and patience 3. It uses 5% uniformly selected
training windows, validation stride 10, train/test stride 1, and train-only
standardization. These deviations are stored in the manifest and final test
summary; compare only with matching controls. Checkpoints are selected by the
lowest validation MSE. Native median forecasts are scored in standardized space.

`prepare_cache.py` builds a fresh hash-checked cache from the release loader and
train-fitted scaler. Cache paths are absolute in generated local manifests;
regenerate the cache when relocating data. No original private cache is shipped.
`test_cache.py` checks the cache/loader round trip and tamper detection on CPU.

`test_bridge.py` covers layouts, padding, sample isolation and gradients without
real weights. `--preflight` requires CUDA and actual weights; it verifies native
API equivalence, zero-gate behavior, gradients and full-window memory. Preflight
performs a diagnostic optimizer step without publishing a trained benchmark.
Local queue controllers and machine-specific CUDA recovery patches are omitted.
