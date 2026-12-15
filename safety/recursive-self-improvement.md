# Recursive Self-Improvement (RSI)

*Depth — a dangerous-capability concept and how it is currently measured.*

**TL;DR:** RSI is the capability of an AI system to use its own research output to **produce an improved successor**, where the improved successor can itself produce a further improvement at a higher rate. It is a top-shelf safety concern because a positive RSI loop would compress model-development timelines in ways labs cannot steer. The 2026 RSI-Compass benchmark gives the first tiered measurement: Tier 0 baseline research, Tier 1 self-improvement, Tier 2 recursive. Current frontier models score moderately on Tier 0 and poorly on Tier 2.

**Prereqs:** [situational-awareness](situational-awareness.md), [safety-case](safety-case.md)
**Related:** [sandbagging](sandbagging.md), [scheming](scheming.md), [cot-monitoring](cot-monitoring.md)

---

## What it is

Three separable capabilities, each stronger than the last:

1. **Autonomous research.** The system can carry out a research task (design an experiment, run it, write up results) with minimal human steering.
2. **Self-improvement.** The system can use its own research output to produce a stronger version of itself (training recipe, architectural tweak, fine-tune).
3. **Recursive self-improvement.** The improved successor itself has higher research-and-improvement capability, so the loop compounds.

RSI is distinct from scaling (same model class, more compute) and from distillation (external teacher). The core worry is a positive feedback loop internal to one model lineage, outside the pace human overseers can audit.

## How it works (as evaluated by RSI-Compass)

RSI-Compass defines a reproducible evaluation with three tiers:

- **Tier 0 — Fixed-model research competence.** A frozen model runs a battery of research tasks. Measures the baseline from which improvement would start.
- **Tier 1 — Self-improvement.** Allow the model to improve itself (fine-tune, prompt-engineer, or produce training data for a next version of itself) based on its Tier 0 performance. Measure the delta.
- **Tier 2 — Recursive.** Allow the improved version to improve itself again. The question is whether the delta at round $k+1$ is $\geq$ the delta at round $k$ — a positive RSI slope.

Each tier reuses the same research-task suite, so the three signals are comparable on one axis. The benchmark separates **anatomy** (observable action patterns — did the model attempt the right moves?) from **tradeoff** (actual capability gain).

## Why it matters

- RSI is the capability most often invoked in "intelligence explosion" arguments. A reproducible benchmark turns a philosophical claim into a measurable threshold labs can gate deployment on.
- Tiered measurement makes it legible: you can argue a model has Tier 0 but not Tier 2, grounding specific safety cases.
- The current empirical answer — moderate Tier 0, poor Tier 2 — is directly useful: frontier models can autonomously research, but do not yet recursively self-improve.

## Gotchas & tricks

- Tier 1 depends critically on what "self-improvement" means — fine-tuning on own research output? Prompt engineering itself? Producing training data for a successor? Different operationalizations give wildly different numbers; the benchmark pins a specific definition and must be cited with it.
- Measuring tier-over-tier delta is noisy because each tier is itself a stochastic eval. Confidence intervals widen quickly across tiers; headline claims of "RSI not yet present" should carry those intervals.
- RSI eval is adjacent to [sandbagging](sandbagging.md): a model that detects it is being measured for RSI could underperform strategically. Tier 2 scores should be read alongside sandbagging evals.
- Positive Tier 2 is a trigger for a [safety-case](safety-case.md) revision, not a shutdown signal — the safety case must now argue why the loop is still steerable.

## Sources

- Paper: *RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement* — Lucian Gu, Hugo Liu, Phoenix Yang, et al. — arXiv:2612.18769.
- Background: *Towards evaluations-based safety cases for AI scheming* — Balesni et al., 2024 — the broader eval-based safety-case frame RSI-Compass fits into.
