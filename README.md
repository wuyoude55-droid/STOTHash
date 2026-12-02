# STOTHash

**STOTHash: Spatio-Temporal Sparse Attention with Optimal Transport Guidance and Hash Routing for Time-Series Foundation Model Adaptation**

**Youde Wu, Liang Xie, Jinhao Ding**  
Research code for AAAI 2027.

[Technical Appendix (PDF)](./STOTHash_Technical_Appendix.pdf) provides the complete
proofs, full 9-benchmark results, cross-backbone tables, ablations, and routing
diagnostics.

STOTHash adapts frozen time-series foundation models with selective
cross-variable interaction. During training, sampled Sinkhorn optimal transport
(OT) affinities supervise transport-pattern hash codes and neighbor rankings.
At inference, binary codes retrieve Top-K variables without pairwise Sinkhorn
computation. OT-aware sparse attention then exchanges patch-level information
within those neighborhoods.

This release contains the Chronos-2 implementation, controlled module ablations,
cross-backbone adapter interfaces, and optional native Toto/TiRex transfer
scripts. Datasets, pretrained weights, trained checkpoints and experimental
results are downloaded or generated separately. CLI examples below match the
released parsers; CPU and syntax checks do not establish reproduced paper scores.

## Directory layout

```text
.
|-- chronos-2/chronos_spatial_v3/  # model, loader, train/eval, four-way ablation, tests
|-- Ablation/
|   |-- src/ablation/             # STOTHash, CoRA, AdaPTS bridges and protocol helpers
|   |-- experiments/             # CoRA longest-prefix and Moirai zero-shot runners
|   `-- tests/                    # lightweight CPU protocol checks
|-- stothash_native_transfer/
|   |-- reference/               # transfer-specific STOTHash core
|   |-- bridge.py, run.py         # native Toto/TiRex adapter and train/test runner
|   `-- prepare_cache.py          # reproducible train-standardized cache preparation
|-- STOTHash_Technical_Appendix.pdf # proofs, full results, ablations and diagnostics
|-- docs/                         # source provenance, dependencies and verification
|-- requirements.txt              # core Chronos-2 environment
|-- requirements-backbones.txt    # optional cross-backbone environment
`-- LICENSE
```

## Installation

Use Python 3.11+ for the core implementation. Install a suitable
[PyTorch build](https://pytorch.org/get-started/locally/) for your machine, then
run from the repository root:

```bash
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS or
`.\.venv\Scripts\Activate.ps1` in PowerShell, then:

```bash
python -m pip install -r requirements.txt
```

The CPU checks were run using PyTorch 2.10.0, NumPy 2.4.6, pandas 2.3.3,
Chronos Forecasting 2.3.0 and Transformers 4.57.6. The requirements specify
compatible ranges, not a fully locked environment. No new environment install,
GPU training or real-weight forecast was performed for release verification.
Record resolved package versions, source revisions and model revisions with runs.

### Download pretrained backbones

Install requirements to obtain the Hugging Face `hf` CLI. Run from the root:

```bash
hf download amazon/chronos-2 --local-dir chronos-2/models/amazon-chronos-2
hf download thuml/sundial-base-128m --local-dir Ablation/models/sundial-base-128m
hf download Salesforce/moirai-1.0-R-small --local-dir Ablation/models/moirai-1.0-R-small
hf download google/timesfm-2.5-200m-pytorch --local-dir Ablation/models/timesfm-2.5-200m-pytorch
```

Official model cards: [Chronos-2](https://huggingface.co/amazon/chronos-2),
[Sundial](https://huggingface.co/thuml/sundial-base-128m),
[Moirai](https://huggingface.co/Salesforce/moirai-1.0-R-small), and
[TimesFM](https://huggingface.co/google/timesfm-2.5-200m-pytorch).
For reproducibility, add `--revision` with the exact upstream snapshot commit.
Sundial requires its downloaded configuration and custom modeling files as well
as its weights. External models retain their licenses; Moirai's model card
specifies CC BY-NC 4.0. See [external components](docs/THIRD_PARTY.md).

## Nine benchmarks and dataset preparation

Obtain the original datasets under their respective terms. Place prepared data
under `datasets/`, set `TS_DATA_ROOT`, or pass `--data_path` explicitly.
The directory spelling `Weathe/` below is retained to match the source registry.

| Benchmark | CLI family | Default path relative to dataset root | Split (train/validation/test) |
| --- | --- | --- | --- |
| CSI300 | `stock` | `Stocks_close/CSI300_close.xlsx` | 70/10/20 |
| NASDAQ100 | `stock` | `Stocks_close/NASDAQ100_close.xlsx` | 70/10/20 |
| PEMS03 | `pems` | `PEMS_flow/PEMS03_feature0.xlsx` | 60/20/20 |
| PEMS04 | `pems` | `PEMS_flow/PEMS04_feature0.xlsx` | 60/20/20 |
| PEMS07 | `pems` | `PEMS_flow/PEMS07_feature0.xlsx` | 60/20/20 |
| PEMS08 | `pems` | `PEMS_flow/PEMS08_feature0.xlsx` | 60/20/20 |
| Solar | `weather` | `Weathe/Solar.csv` | 70/10/20 |
| Electricity | `weather` | `Weathe/electricity.csv` | 70/10/20 |
| Weather2K | `weather` | `Weathe/weather2k_t_float32.npy` | 70/10/20 |

The loader accepts `.xlsx`, `.csv`, `.npy` and `.npz`. Stock Excel workbooks
use a `log_returns` sheet with a leading date/index column. PEMS Excel files
use the first sheet with a leading time/index column. For original PEMS arrays,
use e.g. `--family pems --dataset PEMS08 --data_path datasets/PEMS/PEMS08.npz`.
An NPZ must contain `data`; a `[time, variables, features]` array selects
feature 0. NPY input must be time-major `[time, variables]` (or the same
three-dimensional layout). Tabular Solar/Electricity data use a header and
optional leading time column, detected automatically for these registry entries.
Prepare Weather2K as time-major numeric float32 data with a fixed station/variable
order. Preprocessed financial panels and their dates/universe must match the
intended experimental setting; index names alone do not define identical panels.

Use finite, consistently preprocessed matrices. Tabular loaders retain the
original forward/backward filling before splitting; if missing values are
present, prepare them causally within split boundaries first and record the
preprocessing. There is no automatic raw-data downloader or stock-panel builder.

The default protocol follows the [Time-Series-Library long-term forecasting
setup](https://github.com/thuml/Time-Series-Library): chronological splits,
stride 1 in train/validation/test, and validation/test histories overlapping
previous splits while prediction targets stay inside the scored split.
Fit per-variable mean/std on training time points only and apply that scaler
to validation/test. Report standardized-space MSE and MAE; select the adapter
checkpoint with the lowest validation MSE. Compare methods only with identical
data, splits, strides, preprocessing/scaler, prediction horizon and metric space.
Each run records its split/scaler settings. Reduced training fractions,
non-unit strides, diagnostic limits or raw-space metrics are deviations and
are annotated in the release's configuration/summary metadata.

## Chronos-2 training and evaluation

Run commands from the repository root. These PEMS08 examples use L=96, H=12
and the 60/20/20 protocol. They demonstrate the released CLI and are not a claim
that these settings reproduce every table or its full horizon/seed matrix.

Train the full adapter:

```bash
python chronos-2/chronos_spatial_v3/train.py --family pems --dataset PEMS08 --data_path datasets/PEMS/PEMS08.npz --official_model_dir chronos-2/models/amazon-chronos-2 --output_root outputs/pems08_full --lookback_len 96 --pred_len 12 --train_ratio 0.6 --val_ratio 0.2 --test_ratio 0.2 --train_stride 1 --val_stride 1 --eval_stride 1 --train_fraction 1.0 --batch_size 4 --eval_batch_size 4 --backbone_batch_size 64 --num_epochs 10 --patience 3 --seed 1234 --cross_mode selective --routing_mode hash --num_cross_layers 1 --cross_residual_scale 0.1 --hash_top_k 4 --hash_code_dim 128 --hash_hidden_dim 128 --ot_loss_weight 1.0 --ot_rank_loss_weight 0.1 --hash_balance_loss_weight 0.1 --hash_quantization_loss_weight 0.1 --hash_decorrelation_loss_weight 0.01
```

Evaluate the selected adapter checkpoint; repeat the training data/split,
lookback and horizon settings explicitly:

```bash
python chronos-2/chronos_spatial_v3/eval.py --family pems --dataset PEMS08 --data_path datasets/PEMS/PEMS08.npz --official_model_dir chronos-2/models/amazon-chronos-2 --ckpt_path outputs/pems08_full/checkpoints/best.pt --output_root outputs/pems08_full --save_tag best_test --lookback_len 96 --pred_len 12 --train_ratio 0.6 --val_ratio 0.2 --test_ratio 0.2 --train_stride 1 --eval_stride 1 --batch_size 4 --eval_batch_size 4 --backbone_batch_size 64 --seed 1234
```

Evaluate the frozen backbone without a spatial adapter:

```bash
python chronos-2/chronos_spatial_v3/eval.py --family pems --dataset PEMS08 --data_path datasets/PEMS/PEMS08.npz --official_model_dir chronos-2/models/amazon-chronos-2 --output_root outputs/pems08_zeroshot --cross_mode none --lookback_len 96 --pred_len 12 --train_ratio 0.6 --val_ratio 0.2 --test_ratio 0.2 --train_stride 1 --eval_stride 1 --batch_size 4 --seed 1234
```

Training writes adapter-only `checkpoints/best.pt` and resumable `last.pt`;
configuration and history are in `results/config.json` and
`results/train_summary.json`. Evaluation writes `results/eval_best_test.json`
for the command above. Outputs are gitignored. Evaluation loads model settings
from the checkpoint, but data/split/window CLI settings must still match training.
Only load checkpoints you trust.

### Four-way module ablation

The launcher compares frozen Chronos-2, Dense OTSA, Full STOTHash and the
expensive Direct-OT oracle. First inspect its printed commands:

```bash
python chronos-2/chronos_spatial_v3/run_module_ablation.py --family pems --dataset PEMS08 --data_path datasets/PEMS/PEMS08.npz --official_model_dir chronos-2/models/amazon-chronos-2 --output_root outputs/module_pems08_h12 --lookback_len 96 --pred_len 12 --batch_size 4 --num_epochs 10 --train_ratio 0.6 --val_ratio 0.2 --test_ratio 0.2 --train_stride 1 --val_stride 1 --eval_stride 1
```

Append `--run` to execute. The output root must be new. `protocol.json` records
the comparison setup and deviations. The launcher fixes full-STOTHash OT/ranking
weights to 1.0/0.1 and trains each adapter for the requested epoch budget with
patience disabled, then evaluates the validation-selected checkpoint. The
Direct-OT oracle recomputes pairwise OT and is an analysis control.
See [architecture details](chronos-2/chronos_spatial_v3/DESIGN.md).

## Optional cross-backbone comparisons

The `Ablation/src/ablation` package supplies frozen Moirai, Sundial and TimesFM
bridges and STOTHash/CoRA/AdaPTS adapters. The released standalone experiment
CLIs are the CoRA longest-prefix comparison and the frozen Moirai Solar check;
a general STOTHash training CLI for all three backbones is not present.

Use a separate environment for optional backbones. The official
[Uni2TS dependencies](https://github.com/SalesforceAIResearch/uni2ts/blob/main/pyproject.toml)
currently require torch<2.5 and NumPy 1.26; resolve its requirements separately
from the tested core environment. Install the optional imports with:

```bash
python -m pip install -r requirements-backbones.txt
python -m pip install pytest
```

Bridge code uses upstream internal tensor interfaces. Pin and record compatible
upstream revisions; a fresh optional dependency installation and real-weight
compatibility were not tested as part of this release. CoRA's original Plugin
is loaded from a separate checkout, retaining its upstream terms:

```bash
git clone https://github.com/decisionintelligence/CoRA.git external/CoRA
```

This default location is discovered automatically. For AdaPTS comparisons,
install [AdaPTS](https://github.com/abenechehab/AdaPTS) separately or place its
checkout in `external/AdaPTS`; its `adapts.adapters.MultichannelProjector` is
imported only when that adapter is constructed.

After installing the corresponding runtime and downloading the backbone:

```bash
python Ablation/experiments/cora_longest_prefix.py --model sundial --dataset solar --data-root datasets --output-root outputs/cora_prefix --batch-size 1 --epochs 15 --patience 2
python Ablation/experiments/eval_moirai_solar_zeroshot.py --data-root datasets --output-root outputs/moirai_zeroshot --horizons 96 192 336 720 --window-batch-size 4
```

The CoRA runner accepts `--model moirai|timesfm|sundial` and
`--dataset csi|solar|weather2k|electricity`. It uses L=256, validation stride 10,
one longest-horizon training run with shorter prefix scores, and Weather2K
training stride 2. These deviations are recorded in config and summary outputs;
they must not be compared as independently trained, stride-1 formal runs.
The Moirai zero-shot CLI requires CUDA, uses all stride-1 test windows, and
selects no adapter checkpoint because its backbone is frozen.

### Native Toto / TiRex transfer

The optional native runner preserves the original transfer configuration,
including zero-initialized residual gates, two OTSA layers, 128-bit codes and
OT/ranking weights 0.4/0.1. It is distinct from the main four-way ablation core.
See [native transfer details](stothash_native_transfer/README.md).

Install each native runtime following [Toto](https://github.com/DataDog/toto)
and [TiRex-2](https://github.com/NX-AI/tirex-2) in its own environment. Toto 2.0
requires Python 3.12+; native training requires CUDA and the upstream kernel
build toolchain where applicable. Provide Git source checkouts and checkpoints
in the following ignored default layout (or set `STOTHASH_NATIVE_MODELS_ROOT`):

```text
external/native_models/
|-- Toto2/source/                 # DataDog/toto checkout, including toto2 and dd_unit_scaling
|-- Toto2/checkpoints/Toto-2.0-313m/
|-- TiRex2/source/                # NX-AI/tirex-2 checkout
`-- TiRex2/checkpoints/TiRex-2/
```

```bash
git clone https://github.com/DataDog/toto.git external/native_models/Toto2/source
git clone https://github.com/NX-AI/tirex-2.git external/native_models/TiRex2/source
hf download Datadog/Toto-2.0-313m --local-dir external/native_models/Toto2/checkpoints/Toto-2.0-313m
hf download NX-AI/TiRex-2 --local-dir external/native_models/TiRex2/checkpoints/TiRex-2 --include config.json model.safetensors
python stothash_native_transfer/prepare_cache.py --data-root datasets --output data_cache/native
```

Run with the selected backbone's Python environment, from the repository root:

```bash
python stothash_native_transfer/run.py --backbone toto --dataset PEMS08 --output outputs/native_transfer --preflight
python stothash_native_transfer/run.py --backbone toto --dataset PEMS08 --output outputs/native_transfer
```

Replace `toto` with `tirex` in its own runtime. Dataset choices are `Solar`,
`Electricity`, `Weather2K` (H=96) and `PEMS08` (H=12). The fixed protocol uses
L=256, 5% uniformly sampled training windows, validation stride 10, train/test
stride 1, seed 2024, at most 15 epochs, patience 3 and validation-MSE selection.
The reduced training fraction and validation stride are explicit deviations.
The runner records data/source hashes and full-test standardized MSE/MAE in
`manifest.json` and `test.json`. No native GPU preflight or training was rerun
for this release.

## Resource overrides

| Variable | Meaning |
| --- | --- |
| `TS_DATA_ROOT` | Dataset root; default `<repo>/datasets` |
| `TS_PROJECT_ROOT` | Explicit project root for Chronos resource resolution |
| `STOTHASH_CHRONOS2_MODEL_DIR` | Default Chronos-2 snapshot; CLI `--official_model_dir` takes precedence |
| `STOTHASH_ABLATION_MODELS_ROOT` | Optional backbone snapshots; default `Ablation/models` |
| `STOTHASH_MOIRAI_MODEL_DIR` | Snapshot used by the standalone Moirai zero-shot script |
| `STOTHASH_CORA_ROOT` | External CoRA implementation root |
| `STOTHASH_ADAPTS_ROOT` | External AdaPTS checkout (otherwise installed package) |
| `STOTHASH_NATIVE_MODELS_ROOT` | Native source/checkpoint tree |
| `STOTHASH_NATIVE_CACHE_MANIFEST` | Native cache manifest; default `data_cache/native/manifest.json` |

## Lightweight verification

These commands require no pretrained weights or benchmark data:

```bash
python -B -m unittest discover -s chronos-2/chronos_spatial_v3/tests -v
python -B -m unittest discover -s stothash_native_transfer -p "test_*.py" -v
python -B tools/check_ablation_cpu.py
python -B tools/audit_release.py
```

The ablation helper executes the existing CPU test functions without requiring
pytest. In an environment with pytest, the equivalent command is
`python -B -m pytest -p no:cacheprovider Ablation/tests -q`.
[Release verification](docs/VERIFICATION.md) describes the executed checks and
their limits; [source provenance](docs/source_manifest.json) records copied
sources and original hashes before release edits.

## Citation

```bibtex
@inproceedings{wu2027stothash,
  title     = {{STOTHash}: Spatio-Temporal Sparse Attention with Optimal Transport Guidance and Hash Routing for Time-Series Foundation Model Adaptation},
  author    = {Wu, Youde and Xie, Liang and Ding, Jinhao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

This is a citation template for the supplied AAAI 2027 manuscript metadata;
volume, pages and DOI are omitted until verified publication metadata exists.

## License

STOTHash code is released under the [MIT License](LICENSE), copyright
2026-2027 Youde Wu, Liang Xie, Jinhao Ding. See
[external components](docs/THIRD_PARTY.md) for separate upstream terms.
