# Cross-backbone adapters and comparison experiments

The STOTHash patch adapter is in `src/ablation/adapters/v3.py`. It imports the
release's `chronos-2/chronos_spatial_v3/modeling.py`. Frozen bridges preserve the
native TimesFM decoding head, Sundial flow sampler, and Moirai packed
context/masked-future distribution head. CoRA has separate embedding and
denormalization proxies; AdaPTS wraps a frozen backbone with channel mappings.

See the [root README](../README.md) for setup, commands and resource overrides.
Third-party backbones, CoRA and AdaPTS implementations are installed separately.
`STOTHASH_CORA_ROOT` accepts either a checkout containing
`ts_benchmark/plugin/plugin.py` or a root containing `official_cora/plugin.py`.

`experiments/cora_longest_prefix.py` is an existing CoRA comparison runner for
Moirai, TimesFM and Sundial. It is not a general STOTHash transfer trainer.
It uses L=256, validation stride 10, and one longest-horizon model with prefix
scores for shorter horizons. Weather2K also has training stride 2. These
protocol differences are recorded in config and summary outputs.
`eval_moirai_solar_zeroshot.py` evaluates the frozen Moirai Solar baseline.

The package exposes STOTHash/AdaPTS bridges for custom runners; it does not
contain a standalone training CLI for every backbone/adapter combination.
Historical local smoke-test claims are not new release validation results.
The release checks validate CPU adapter behavior; real-weight execution is
required to verify upstream-version compatibility and benchmark accuracy.
