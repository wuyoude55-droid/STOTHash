# STOTHash on Chronos-2

This is the maintained four-way module comparison implementation.

| Variant | Routing |
| --- | --- |
| `chronos2` | Frozen Chronos-2, no spatial adapter |
| `dense_otsa` | All non-self variables, no learned hash router |
| `full_stothash` | OT-supervised continuous training codes; binary Top-K inference |
| `direct_ot_oracle` | Expensive exact patch-OT Top-K control |

See [DESIGN.md](DESIGN.md) for architecture and the [root README](../../README.md)
for installation, data formats, exact CLI commands and protocol requirements.
The launcher defaults to printing commands; `--run` executes them in a new
output directory. Full-STOTHash launcher weights are OT=1.0 and OT ranking=0.1.
The optional native transfer reference uses a different fixed configuration;
its checkpoints are not interchangeable with this implementation.

CPU checks, from the release root:

```bash
python -B -m unittest discover -s chronos-2/chronos_spatial_v3/tests -v
```
