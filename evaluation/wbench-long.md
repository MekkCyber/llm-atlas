# WBench-Long — minute-to-hour interactive world model benchmark

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A benchmark of **840 first-person navigation sessions** across **120 environments**, with rollouts from **one minute to one hour**, for evaluating interactive world models. The protocol uses **equal-duration inverse-action scripts**, **local motion estimation** to limit pose drift, and **gated revisit verification** to exclude stationary or collapsed rollouts. Validates metrics against human studies. Across 17 open-weight models, sustained control and spatial memory remain unsolved.

**Prereqs:** [_rl](../post-training/_rl.md), [livecodebench](livecodebench.md) (for benchmark-protocol reference)
**Related:** [aime](aime.md), [mmlu](mmlu.md)

---

## What it is

World-model benchmarks pre-WBench-Long typically evaluate 5–30 second clips. At that horizon, most models look competent. Real applications (self-driving, embodied planning, interactive games) need **minutes to hours** of stable control and memory of past observations.

WBench-Long is the first widely-usable benchmark that forces world models to show **sustained control** and **spatial memory** on realistic timescales.

## How it works

### Dataset

- **120 environments** — indoor + outdoor, varied layouts.
- **840 first-person navigation sessions** — ground-truth video + action streams.
- **Duration range:** 1 minute → 1 hour per session.

### Evaluation protocol

1. **Equal-duration inverse-action scripts.** Rather than prompting the model with free actions, WBench-Long drives it with **scripted action sequences of equal duration across models**, so comparisons are not confounded by action-space differences or by one model's policy choosing short rollouts.
2. **Local motion estimation** — a lightweight ego-motion estimator (not GT) tracks the generated video's implied camera trajectory, used to compute rotation and translation error against ground truth. Local rather than global pose keeps the metric robust to small accumulated drift.
3. **Gated revisit verification.** The benchmark includes **revisit tasks**: the agent returns to a location visited $N$ seconds earlier. Scoring requires visual match and consistent pose at revisit. Stationary rollouts (where the model refuses to move) and collapsed rollouts (where generation decays into noise) are filtered by gating criteria.
4. **Validation.** The automated metrics are cross-checked with **human studies** and **controlled failure injection** (deliberately degraded rollouts) to confirm they rank models as humans do.

### Reported metrics

- **Generation stability** vs. duration (fraction of sessions reaching each duration without collapse).
- **Rotation error** (ego-motion rotation error, compared to GT).
- **Revisit success** as a function of the gap between first visit and revisit.

## Why it matters

- **The first benchmark to exposes memory as the bottleneck.** On short clips every modern diffusion video model looks fine; on hour-long rollouts, **revisit success drops sharply as the gap between visits grows**. The field now has a shared quantitative handle on world-model memory.
- **Sorted the field.** Across 17 open-weight models, most reach generation limits within minutes; several show rising rotation error late in hour-long rollouts.
- **Reproducible protocol.** Equal-duration scripts + automated metrics eliminate the "cherry-picked clips" critique of prior world-model evaluations.

## Gotchas & tricks

- **Local vs. global pose.** The ego-motion metric is local; small per-frame drift accumulates into large global drift. WBench-Long reports both; headline is the local one.
- **Revisit requires visual + pose match.** A model that generates a *different* but plausible version of the old location scores 0. This is intentional (memory of the specific scene), not a bug.
- **Action space matters.** The benchmark normalizes by driving models with the same scripted actions; models with their own high-level planners are evaluated on the raw video output, not on planning ability.
- **Stationary gaming.** Models that refuse to move stay "in distribution" indefinitely; the gating criteria filter these. Watch the stationary-rate statistic as a sanity check.
- **Closed-source models absent.** The initial release benchmarks 17 **open-weight** models; closed APIs that don't expose action conditioning cannot be evaluated by this protocol.

## Sources

- Paper: *WBench-Long: Benchmarking Interactive World Models from Minute to Hour* — Hengrui Hu, Siyu Ren, Fengjiao Chen, Xuezhi Cao, Henghui Ding (Fudan + Meituan LongCat), 2026 — [arXiv:2612.05396](https://arxiv.org/abs/2612.05396).
- Dataset: WBench-Long release (120 environments, 840 sessions).
- Background: WBench (short-horizon predecessor) and standard FVD/FID video metrics.
