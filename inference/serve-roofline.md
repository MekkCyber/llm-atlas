# ServeRoofline — Latency Modeling Near and Beyond Training Data
*Depth — pair a physics-motivated roofline bound with a learned correction so latency predictors generalize to new GPUs and new models.*

**TL;DR:** Pure-regression latency predictors overfit their training distribution: they perform well on familiar GPUs and models but overestimate latency on new deployments that happen to sit closer to the hardware roofline. ServeRoofline anchors each prediction to a **roofline lower bound** (from public GPU specs) and only *learns the delta* above that bound. On blind evaluation across new GPUs, models, and attention designs, this corrects the overestimation and — crucially — closes most of the remaining error with a **single measured run** on the target hardware. Released alongside **ServeRoofline-Bench**, a blind benchmark of five batches of new measurements.

**Prereqs:** [inference README](README.md)
**Related:** [infergen](infergen.md), [evaluation README](../evaluation/README.md)

---

## What it is

A method and a benchmark. The method predicts **time per output token** by decomposing

$$
\text{TPOT}(\text{GPU}, \text{model}, \text{config}) = \text{Roofline}(\cdot) + \epsilon_\text{learned}(\cdot)
$$

Roofline comes from GPU peak FLOPs, memory bandwidth, and interconnect specs — all public and deterministic. The learned correction $\epsilon$ captures kernel overhead, batching effects, and workload-specific slowdowns.

The benchmark evaluates predictors on **held-out GPUs, held-out models, and held-out attention designs** drawn from 3,286 InferenceX runs and five fresh measurement batches released as ServeRoofline-Bench.

## How it works

Training:

1. Compute the roofline TPOT for each run using published GPU specs.
2. Train a small regressor to predict the residual $\epsilon = \text{measured} - \text{roofline}$ from model/config features.

Evaluation:

- *Near-distribution* (familiar GPU, model, attention): both the roofline and the learned correction are accurate; errors small.
- *Beyond-distribution* (new GPU or new attention): the roofline still holds as a lower bound; the learned correction trained on old GPUs *overestimates* $\epsilon$ because new runs sit closer to the bound.
- *Target-GPU anchoring*: adding **one measured run** on the new GPU — or a few similar measured runs — lets the regressor recalibrate and recover most of the accuracy.

## Why it matters

- **Capacity planning across hardware generations.** Operators need latency estimates for GPUs they haven't fully benchmarked yet. Pure regression breaks silently; roofline + correction fails gracefully (overestimate, not under).
- **Blind-evaluation benchmark.** ServeRoofline-Bench is the first serving-cost benchmark explicitly designed to test "beyond training data" generalization.
- **Cheap recalibration.** Adding a single measured anchor is a much lower bar than full benchmarking campaigns on every new SKU.

## Gotchas & tricks

- **Roofline is only a lower bound.** The correction can be large (and must be learned); the bound anchors generalization, not accuracy on its own.
- **Attention design matters.** Different attention variants (MLA, sliding window) have different arithmetic intensity, which the roofline captures — but only if the predictor is told which variant is in use.
- **Anchor run selection.** The paper's anchoring protocol is simple (one run per target GPU); more careful design probably helps further but wasn't the focus.

## Sources

- Paper: *Estimating LLM Serving Latency: Near and Beyond the Training Data* — Moslem & Kelleher, 2026 — https://arxiv.org/abs/2612.25078
