# Elastic Test-Time Search Serving (Weir)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A serving layer that treats the per-request sampling count of a test-time search program (best-of-N, tree search, debate) as a load-aware elastic knob. Under deadline-based SLOs that require correct, on-time answers, Weir sizes each search to the current load and, when it must truncate, drops the units the search program's own ranker scored lowest — no judge model, no calibration, no changes to the program or the inference engine.

**Prereqs:** [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md), [../post-training/reasoning/mcts.md](../post-training/reasoning/mcts.md)
**Related:** [../post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md)

---

## What it is

Test-time search (TTS) improves LLM answers by running many generate-and-judge units per prompt: best-of-N, self-consistency, debate, tree search. More units → better answers, slower responses. Under a production SLO that requires on-time **and** correct answers, a fixed per-request budget is wrong at high load (misses deadlines) and wasteful at low load (over-pays for quality that doesn't change). Existing serving systems treat TTS as a black box and let each search run its full budget regardless of load.

## How it works

Weir sits between the application and the inference engine. For each request it:

1. **Decides an elastic k.** Reads current engine queue depth and deadline, and sizes the search's unit count to what fits.
2. **Trims by the program's own ranker.** If k is smaller than the program's default, Weir drops the units the search program itself ranks lowest (e.g. verifier-score tail for best-of-N, UCB-weak nodes for tree search). No separate judge is trained.
3. **Measures quality-of-cut as agreement.** Quality is defined as the rate at which the truncated answer matches the un-truncated one across a sampled test stream — a self-supervised signal, no labeled calibration data required.
4. **Passes through** to the engine: existing search programs and inference stacks run unchanged.

At steady state this is an online controller over k given the current queue; at the request level it is a drop-list over the program's own ranked unit set.

## Why it matters

- **Up to 2× SLO attainment** versus existing serving systems that use fixed k.
- **Supports search programs other systems can't run** because Weir does not require the search to expose a differentiable or calibrated score — just an internal ranking.
- **Robust under time-varying load.** Fixed k is tuned to one load point; Weir rebalances continuously.
- Fits the shape of modern post-training deployment: o1/R1-style scaffolds, best-of-N verifiers, and CoT self-consistency are all fundamentally TTS programs under an SLO budget.

## Gotchas & tricks

- **Ranker quality matters.** If the program's internal ranker is weak, cuts hurt quality faster than at the same k with a stronger ranker.
- **Agreement ≠ accuracy.** Weir optimizes served-vs-standalone agreement; a systematically wrong program will look "high quality" by this metric.
- **Cold start.** Agreement estimates need a short warm-up window before Weir's cuts can be trusted.
- **Composability with batching.** Elastic k interacts with continuous batching; Weir's benefit is largest when the engine can absorb variable k without re-batching stalls.

## Sources

- Paper: *Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs* — Cho, Lim, Choi, Ye, Lee, Gwak, Kwon (KAIST / Georgia Tech, 2026) — [arXiv:2612.28028](https://arxiv.org/abs/2612.28028).
