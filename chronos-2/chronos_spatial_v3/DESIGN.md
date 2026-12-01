# STOTHash: four-way module ablation definition

All variants share the frozen Chronos-2 backbone, the same data split,
optimizer schedule, random seed, OTSA layer count, residual initialization,
and evaluation code.  The OTSA attention/FFN modules are constructed before
the optional hash encoder, so the same seed also gives Dense, Full, and
Direct-OT identical common-parameter initialization. The only intended
difference is the spatial-routing module described below.

## Shared OTSA

For a target variable and its routed neighbours, OTSA applies patch-level
attention and adds the attention and FFN corrections with the fixed residual
scale configured by `cross_residual_scale` (0.1 in the formal runs).
`Dense OTSA`, `Full STOTHash`, and `Direct-OT oracle` all use this same
attention module.

## Full STOTHash

During training, a temporal hash encoder maps each variable's patch sequence
to a continuous code.  A sampled, detached Sinkhorn OT teacher supervises
both OT-affinity matching and OT-neighbour ordering, with weights 1.0 and 0.1
respectively.  At deployment, the binary hash codes select Top-K neighbours;
only those neighbours enter OTSA.

The OT teacher is a training-only supervisor.  The learned binary router is
the deployable component.  Consequently, a loss-only toggle is not a
module-level STOTHash ablation and is deliberately absent from this runner.

## Controls

- **Chronos-2:** removes the entire spatial adapter.
- **Dense OTSA:** removes the hash/OT learning-and-routing module and sends all
  non-self variables to OTSA.
- **Direct-OT oracle:** removes the learned hash module and routes the same
  Top-K budget using exact, detached all-pair OT affinity.  Candidate OT
  computation is chunked to bound memory; it remains intentionally expensive.

## Implementation invariants

- `routing_mode=hash` creates `TemporalHashEncoder` and exposes hash losses.
- `routing_mode=dense` and `routing_mode=direct_ot` have no hash encoder and
  all hash/OT auxiliary weights are zeroed by the launcher.
- Dense OTSA attends to exactly `N - 1` neighbours; Direct-OT attends to the
  configured Top-K non-self neighbours.
- Evaluation hashes only for the full method.  Direct-OT recomputes its oracle
  affinity from detached backbone patch representations.
