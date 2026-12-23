# IcePop (exact-score-centered RL)
*Depth — group-relative policy optimization with exact score centering instead of a group-mean baseline.*

**TL;DR:** A GRPO-family loss used in INTELLECT-4's asynchronous RL. Instead of centering group scores by the group mean (as GRPO does), IcePop computes the centering exactly from the sampling distribution — which requires the trainer to see the exact sampled token set and log-probabilities. Paired with router-replay, keeps trainer-sampler mismatch KL below 0.0070 over 1000+ steps.

**Prereqs:** [grpo](grpo.md), [rlvr](rlvr.md), [_rl](_rl.md)
**Related:** [r3-router-replay](../systems/r3-router-replay.md), [partial-rollouts](../systems/partial-rollouts.md), [intellect-4 case study](../case-studies/intellect-4.md)

---

## What it is

A reinforcement-learning loss for post-training large models in an asynchronous rollout + off-policy setting. Builds on GRPO's group-relative advantage but replaces the group-mean baseline with an **exact score centering** term derived from the sampling distribution.

## How it works

GRPO computes advantage as `A = r - mean(r_group)` — the group mean acts as a baseline. This works on-policy but drifts under asynchronous rollouts where the sampling distribution is stale by many steps.

IcePop requires sampling-support capture: for each rollout token the sampler records the exact set of tokens that were in the top-p / top-k truncation plus their log-probabilities. The trainer uses this to:

1. Compute **importance ratios** exactly against the current policy over the truncation support.
2. Center group scores against the exact expected score under the sampling distribution, not the empirical group mean.

Combined with:
- **R3 (router replay)**: MoE routing decisions are recorded at sample time and replayed at training time, cutting trainer-sampler mismatch KL by 60%.
- **Staleness policy**: rollouts dispatched more than 64 steps earlier are dropped.
- **Length-penalty weights** adjustable live through the control API.

The result is a stable asynchronous RL loop: trainer-sampler KL below 0.0070 across 1000+ steps, at batch sizes of 2,048–4,096 rollouts grouped by 16 or 32.

## Why it matters

Asynchronous RL for large models bottlenecks on trainer-sampler drift: by the time a rollout reaches the trainer, the policy has moved. GRPO's empirical group-mean baseline covers part of this but is noisy; IcePop's exact centering plus R3 closes most of the remaining gap at tractable overhead (sampling-support capture is ~2% of output throughput; router replay is <1% decode overhead).

## Gotchas & tricks

- **Requires sampler instrumentation.** The sampler must emit the exact truncation support per token. vLLM-style stacks don't do this by default; INTELLECT-4 patched vLLM 0.34 for it.
- **Truncation choice matters.** INTELLECT-4 uses top-p 0.99 with at most 512 tokens per position; narrower support reduces the quality of the exact centering estimate.
- **Pairs with staleness bound.** Even exact centering doesn't help if rollouts are arbitrarily stale; the >64-step drop policy is necessary.
- **Mega-batch at group boundaries.** Group-relative losses need the whole group to arrive at the trainer; async dispatchers must ensure this, which affects batching strategy.

## Sources

- Paper: *INTELLECT-4* — Prime Intellect Team — 2026 — [arXiv:2612.35428](https://arxiv.org/abs/2612.35428)
