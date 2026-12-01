# Mixed-task RL (Maco-RL)

*Depth — train a single agent policy across many task domains at once, with quota-based rollout scheduling and difficulty-tier sampling.*

**TL;DR:** The default modern recipe is "specialize per domain, then merge or distill." **Maco-RL** trains one policy across many task domains simultaneously, and makes it stable with two scheduling moves: a **quota-based scheduler** that caps how many asynchronous rollouts a single task can occupy at once, and **Tri-Buffer Sampling** that routes updates across easy / medium / hard samples so none starves. On Qwen3.5-27B, lifts overall score from **43.6 → 60.1** across two stages of continual task expansion.

**Prereqs:** [_rl](_rl.md), [rlvr](rlvr.md)
**Related:** [grpo](grpo.md), [rl-prompt-curation](rl-prompt-curation.md), [../systems/partial-rollouts](../systems/partial-rollouts.md)

---

## What it is

A recipe for scaling the **set** of tasks an RL-trained policy can handle, under one training run. Not multi-task SFT; not sequential domain curriculum; not post-hoc merging of specialists. One policy, many task distributions, one rollout + update loop, with scheduling primitives that keep the loop healthy.

The naive version — "just sample from a mixture of datasets" — fails for two reasons that Maco-RL names and fixes:

1. **Rollout-time heterogeneity.** Different tasks have very different rollout lengths and acceptance rates. Without quotas, long-rollout tasks starve short-rollout ones of GPU time; stuck tasks block progress on everything else.
2. **Difficulty-mix starvation.** If sampling is uniform, easy tasks (solved quickly, dense positive signal) dominate updates; hard tasks never accumulate enough learning signal; "medium" tasks — where the policy is actually improving — get crowded out.

## How it works

### The policy and the RL method

The base RL algorithm is GRPO-family — Maco-RL is not a new policy update rule. The contribution is in **rollout scheduling** and **sample routing**.

### Quota-based asynchronous rollout scheduling

Rollouts run asynchronously (many envs feeding one updater). Each **task type** $T$ is assigned a quota $q_T$: at most $q_T$ rollouts in flight at any time. A long-rollout task cannot monopolize workers; a stuck environment does not freeze the pipeline.

Quotas are set initially by heuristic (task rollout mean length) and can be adjusted as the run progresses.

### Tri-Buffer Sampling

Rollouts are classified by difficulty into three buffers — **easy**, **medium**, **hard** — based on reward signal or success rate under the current policy. Updates sample from the three buffers according to a schedule (e.g., 20/50/30), so:

- **Easy** keeps the policy grounded and prevents regression.
- **Medium** carries the actual learning signal (where the policy is near its own capability edge).
- **Hard** stays in the training mix so the policy has pressure to grow upward.

Without Tri-Buffer, difficulty collapses to the easiest buffer in the mix as the policy improves.

### Continual expansion

Maco-RL is run in **stages** of continual task expansion: start with a set of task domains, train to convergence, then add more. Reported two-stage run on Qwen3.5-27B: **overall score 43.6 → 60.1**.

## Why it matters

- **One generalist, many tasks, one training run.** Avoids the per-domain specialists + merge overhead that dominates 2024–2025 open RL recipes.
- **Scheduling primitives, not a new algorithm.** The two moves (quotas + Tri-Buffer) compose with any GRPO-family or PPO-family RL stack.
- **Scales with the number of tasks.** The design is explicit about not letting one task dominate; the same recipe should extend to tens of task families.
- **A sober finding about difficulty routing.** Tri-Buffer Sampling makes the hard/medium/easy decomposition a first-class training hyperparameter, not an emergent property of data sampling.

## Gotchas & tricks

- **Quotas need recalibration.** As the policy improves, task rollout lengths change (shorter on easy tasks, longer on hard ones). Recompute every few stages.
- **Difficulty binning is policy-dependent.** "Easy under this policy" is not "easy under a stronger policy." Re-classify periodically.
- **Buffer sizes matter.** Small hard-buffer → noisy update; large easy-buffer → regression pressure. The 20/50/30 kind of mix is a starting point.
- **Doesn't fix reward hacking.** Mixed-task training can hide hacks that would be obvious in a single-task eval. Keep per-task eval dashboards.
- **Compute distribution is the bottleneck, not accuracy.** The win here is keeping GPUs fed at high utilization under mixed workloads; measure wall-clock-per-point-gain, not raw samples processed.
- **Compare against specialist + merge baselines.** Maco-RL is most compelling when it beats or matches specialist + merge at similar compute; always include the baseline.

## Sources

- Paper: *Maco-RL: Scaling Agent Capabilities with Mixed-Task Reinforcement Learning* — Zhang et al., 2026 — arXiv:2611.34703. Introduces quota-based asynchronous rollout scheduling, Tri-Buffer Sampling, and the Qwen3.5-27B 43.6 → 60.1 two-stage result.
