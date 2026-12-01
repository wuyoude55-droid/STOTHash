# Running the optional CoRA comparisons

Run from the release root after following the optional setup in the root README:

```bash
python Ablation/experiments/cora_longest_prefix.py --model sundial --dataset solar --data-root datasets --output-root outputs/cora_prefix --batch-size 1 --epochs 15 --patience 2
```

The complete serial matrix can be launched with Bash:

```bash
TS_DATA_ROOT="$(pwd)/datasets" bash Ablation/experiments/run_cora_longest_prefix.sh
```

The shell launcher sets `PYTHONPATH` for the ablation package. The Python CLI
also resolves the package relative to its own location. Install each official
backbone runtime and provide the downloaded snapshots before executing jobs.
Record the external source revisions and preserve each run's config/summary.
These comparisons use validation stride 10, longest-horizon prefix evaluation,
and Weather2K training stride 2; see the root README for comparison limits.
