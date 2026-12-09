# Training observability (graph-based)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** An LLM-training observability design that builds an **all-rank multi-level dependency graph** of the training job ahead of time, binds runtime measurements to it, and uses the same graph for three jobs: **bottleneck observation**, **root-cause diagnosis**, and **what-if simulation** of alternative plans. Introduced as MGraph by MiniMax. Replaces ad-hoc profilers with a single graph-native substrate. MiniMax reports production gains, accurate pre-deployment plan predictions, and fault localization to a single machine.

**Prereqs:** [ray.md](./ray.md), [dualpipe.md](./dualpipe.md)
**Related:** [partial-rollouts.md](./partial-rollouts.md)

---

## What it is

Large LLM training jobs span thousands of GPUs, mix tensor / pipeline / expert / data parallelism, and expose dozens of failure modes (slow rank, stale collective, imbalanced batch, host-level noise). Traditional profilers show per-rank timelines but don't model the **dependencies between ranks** — so attributing "why is this step slow" or "what would change if we moved this op" needs human reasoning across many disjoint plots.

Training observability as a graph makes the dependency structure first-class. Observation, diagnosis, and simulation all operate on one graph.

## How it works

Three levels of the dependency graph (hence "multi-level"):

1. **Per-op graph.** Every operation in the training step (collectives, GEMMs, MoE dispatch, pipeline sends) is a node; edges are data / schedule dependencies. Built ahead of time from the plan.
2. **Per-rank graph.** Each rank's instantiation of the per-op graph, with its specific collective peers.
3. **Cluster graph.** Ranks tied by communication, scheduling, or failure domain (host, switch, power domain).

Runtime measurements (timings, queue depths, collective completions, OOMs) **bind to graph nodes**. The same graph structure then supports three queries:

- **Observation.** "Where is the step slow?" → highlight the critical path in the current run's bound measurements.
- **Diagnosis.** "Why was rank R slow at step S?" → walk upstream in the dependency graph from the slow node to find the first anomaly.
- **Simulation.** "What if we moved this stage to X ranks / increased micro-batch size?" → re-cost the graph with hypothetical measurements and report predicted step time.

Because all three use one model, cross-queries ("what if we fixed this fault — what's the new critical path?") compose naturally.

## Why it matters

- **Unified substrate.** Production reports from MiniMax indicate pre-deployment plan predictions that match reality and fault localization to a single machine without manual profiling triage.
- **Scales as training jobs scale.** Timeline plots per rank become unreadable at thousands of ranks; a graph with quantitative critical-path marking stays interpretable.
- **Natural fit for MoE + mixed parallelism.** Graph-level reasoning handles asymmetric dependencies (expert parallel, MoE dispatch) that per-rank timelines obscure.
- **Likely template for the next generation of training systems**. Expect open-source training frameworks (DeepSpeed, Megatron, torchtitan) to add graph-native observability substrates in response.

## Gotchas & tricks

- **Graph construction must track the plan.** Any change to parallelism / schedule needs the graph to regenerate; stale graphs produce misleading observations.
- **Binding runtime to nodes requires minor instrumentation overhead.** MiniMax reports it is light; absolute numbers vary by framework and collector implementation.
- **Simulation is only as good as the cost model.** What-if predictions rely on timing models per op; mis-costing a collective leads to mis-estimating plan outcomes. Calibration against a small reference run is standard.
- **Visualization matters.** A graph with millions of nodes is useless without critical-path highlighting and node collapsing. The paper emphasizes multi-level views (per-op → per-rank → cluster) as the right UI.

## Sources

- Paper: *MGraph: A Multi-Level Graph-Based System for Observing, Diagnosing, and Simulating Large-Scale LLM Training* — Qingliang Zhang et al., MiniMax, 2026 — [arXiv:2612.11421](https://arxiv.org/abs/2612.11421).
