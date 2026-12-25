# Async-RL Node Balance
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** In disaggregated asynchronous RL (training nodes on one side, rollout nodes on the other), **data staleness is a consequence of the train/rollout node ratio, not a tunable you set independently**. Fix the node ratio first; then the max-staleness bound W_max is a safety ceiling, not the lever. Training collapses in NVIDIA's reasoning-RL experiments show up only in train-bound configurations, exactly where high staleness is forced.

**Prereqs:** [partial-rollouts.md](partial-rollouts.md), [../post-training/grpo.md](../post-training/grpo.md)
**Related:** [ray.md](ray.md), [../post-training/_rl.md](../post-training/_rl.md)

---

## What it is

Modern LLM post-training (GRPO, PPO, RLVR) splits nodes into two pools: *rollout nodes* that generate on-policy trajectories, and *training nodes* that consume them to update the policy. When the two pools run asynchronously, trajectories arrive at the trainer with some delay — measured as **staleness W**: how many policy updates have happened since the policy that produced the trajectory was active.

The usual control is **W_max**, a cap above which a trajectory is dropped (or down-weighted). The claim in this paper: W_max is downstream of the node ratio. Pick the right ratio and W stays small on its own; pick the wrong ratio and no W_max saves you from throughput and stability loss.

---

## How it works

Model the system as a producer/consumer queue:

- Let $r_\text{roll}$ = trajectory-production rate of the rollout pool (prompts/sec).
- Let $r_\text{train}$ = trajectory-consumption rate of the trainer (prompts/sec).

Two regimes:

- **Rollout-bound** ($r_\text{roll} < r_\text{train}$) — the trainer idles waiting for data, but every trajectory it does consume is fresh (low staleness). Throughput is bottlenecked by the rollout pool.
- **Train-bound** ($r_\text{roll} > r_\text{train}$) — the queue fills, rollouts age in the queue, and the trainer consumes stale trajectories. High staleness, and when the gap widens, training can destabilize.

**Balance the ratio first.** Size the two pools so $r_\text{roll} \approx r_\text{train}$. Then set W_max as an insurance policy, not a scheduler.

In NVIDIA's reasoning-RL ablations, throughput and wall-clock both improve under balanced configurations, and the only observed training collapses are inside the train-bound regime at high staleness — direct evidence the balance controls stability.

---

## Why it matters

Async disaggregated RL is the default modern scaling pattern for GRPO/PPO/RLVR beyond a single node (AsyncVerl, OpenRLHF-Async, NVIDIA's internal stacks). This paper reorders the operator-level checklist:

1. Measure $r_\text{roll}$ and $r_\text{train}$ at target batch and sequence length.
2. Pick the node count on each side so the two rates match.
3. Set W_max to a conservative cap (e.g., a few updates) and verify it rarely bites.

That is cheaper than retuning W_max under every workload change.

## Gotchas & tricks

- **Rates are workload-specific.** Longer generations slow $r_\text{roll}$; larger model shards slow $r_\text{train}$. Rebalance on any change.
- **Elastic pools.** Static split is easy; dynamic rebalancing in response to measured queue depth is better but harder to make stable.
- **Rollout variance.** If some prompts generate much longer rollouts than others, $r_\text{roll}$ has heavy-tailed variance — balance on p95 not mean.
- **W_max still matters for safety.** Even in balanced systems, spurious rollout spikes can produce stale batches; a cap prevents the one that gets through from destabilizing training.

## Sources

- Paper: *Asynchronous RL Done Right: Balance the Nodes Before Bounding Staleness* — Fujii, Iso, Li, et al. (NVIDIA), 2026 — [arXiv:2612.39594](https://arxiv.org/abs/2612.39594).
