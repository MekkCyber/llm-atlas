# Capability-Frontier Curriculum
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A self-targeting task-synthesis loop for agent RL. The current policy proposes edits to seed tasks, attempts them, and the loop retains only tasks the policy solves in a narrow "just-barely-solvable" band (e.g., 20–60% success). As the policy improves, the band moves with it. No human-curated difficulty ladder is needed. Introduced in *Training at the Capability Frontier* (Google Cloud AI, 2026).

**Prereqs:** [rl-prompt-curation.md](./rl-prompt-curation.md), [rlvr.md](./rlvr.md), [_rl.md](./_rl.md)
**Related:** [grpo.md](./grpo.md), [../agents/README.md](../agents/README.md), [rejection-sampling.md](./rejection-sampling.md)

---

## What it is

RL for agents is bottlenecked by prompts: too easy and every rollout succeeds (no gradient from the positive advantage), too hard and no rollout succeeds (no positive to compare against). The sweet spot moves as the policy learns. Capability-frontier curriculum fixes this by making the task generator policy-aware: it proposes new tasks, tests them against the current policy, and keeps only the ones in the frontier band.

## How it works

Each curriculum iteration, given a seed task pool and the current policy $\pi_\theta$:

```
for seed in pool:
    candidates = policy_guided_edit(seed)  # the SAME policy proposes variants
    for c in candidates:
        rollouts = [pi_theta(c) for _ in range(K)]
        success_rate = mean(verify(r) for r in rollouts)
        if P_LOW <= success_rate <= P_HIGH:
            keep(c)
rl_update(pi_theta, kept_tasks)
```

Typical frontier band $[P_{\mathrm{low}}, P_{\mathrm{high}}] = [0.2, 0.6]$. Below the band ⇒ unlearnable right now; above ⇒ already learned. The edit operator is prompted via the policy itself (make the task require one more hop, swap in a harder source, add a plausible distractor), so edits reflect the policy's own notion of what's "harder."

The retained tasks replace a fraction of the batch each RL step; the rest come from the previous mixture to prevent drift. The frontier naturally shifts upward over training.

## Why it matters

Hand-written difficulty ladders don't scale — every new agent domain needs a new ladder. Random synthesis dilutes the RL signal with easy or impossible prompts. The capability-frontier approach is fully self-contained (only needs the policy and a verifier) and keeps the RL signal maximally informative throughout training. In the paper, this translates to consistent gains on search-agent benchmarks under fixed compute.

Expect this pattern in agent post-training stacks as a default, especially for tasks where synthetic variation is cheap.

## Gotchas & tricks

- **Mode collapse of the edit operator.** If the operator only knows one way to make things harder, the curriculum becomes a narrow distribution. Rotate several edit prompts.
- **The band width matters.** Too narrow ⇒ few tasks survive the filter; too wide ⇒ signal dilution. A sliding window tracking the actual rollout success distribution works better than a fixed band.
- **Verifier quality dominates.** The frontier filter is only as good as the verifier; a flawed verifier promotes tasks that "look just-hard-enough" but actually have broken ground truth.
- **Overfitting to the edit distribution.** The agent learns to beat the operator's style of variation, not the underlying task family. Mix in occasional unedited seeds from a held-out pool.
- **Composes with GRPO group-relative advantages** naturally: within the frontier band, group variance is highest, so GRPO's z-score normalization gives the largest update magnitudes exactly where they're most informative.

## Sources

- Paper: *Training at the Capability Frontier: Self-Improving Search Agents via Policy-Guided Task Synthesis* — Xiong, Tang, Wu, Li, Yu, Google Cloud AI / Georgia Tech, 2026 — [arXiv:2612.28290](https://arxiv.org/abs/2612.28290).
