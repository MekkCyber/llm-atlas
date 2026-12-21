# REINFORCE-K
*Depth — a simpler asynchronous-RL objective for LLMs that keeps importance sampling unclipped and penalizes KL to the rollout policy.*

**TL;DR:** PPO-style clipping is the usual tool for stability in async LLM RL, but it biases the gradient and hides staleness. REINFORCE-K drops the clip entirely, keeps the raw importance ratio $\pi_\theta/\pi_{\text{rollout}}$, and adds a *forward-KL* penalty from the learner back to the rollout engine's recorded probabilities. For bounded ratios, importance-weight variance is bounded, and the per-token reward term stays an unbiased estimator of the on-policy gradient. Reported stable on long-horizon tool-calling agents and reasoning without PPO-clip kernel engineering.

**Prereqs:** [ppo.md](ppo.md), [grpo.md](grpo.md), [_rl.md](_rl.md)
**Related:** [reasoning/online-policy-mirror-descent.md](reasoning/online-policy-mirror-descent.md) · [../systems/partial-rollouts.md](../systems/partial-rollouts.md) · [rlvr.md](rlvr.md)

---

## What it is

An async-RL policy objective introduced by Hu et al. (NVIDIA, 2026, arXiv 2612.27713). It belongs to the same family as PPO/GRPO — one-step episodes, terminal rewards, reference-model KL — but swaps the two stability knobs that family relies on (PPO clip + a small number of inner steps) for a single KL regularizer tied to the rollout distribution.

The target setting is *asynchronous* RL where the rollout engine's samples lag the learner. In that regime the ratio $\pi_\theta/\pi_{\text{rollout}}$ is routinely far from 1, PPO's clip kicks in for most tokens, and the update becomes biased in ways that are hard to diagnose.

## How it works

Let $\pi_{\text{rollout}}$ be the distribution the rollout worker recorded when it generated token $o_t$, and $\pi_\theta$ the current learner. The REINFORCE-K objective is:

$$
J_{\text{RF-K}}(\theta) = \mathbb{E}\!\left[ \frac{\pi_\theta(o_t \mid \ldots)}{\pi_{\text{rollout}}(o_t \mid \ldots)} \cdot A(o) \right] - \beta \cdot \mathbb{E}\!\left[ \mathrm{KL}(\pi_\theta \,\|\, \pi_{\text{rollout}}) \right]
$$

where $A(o)$ is the per-response advantage (group-relative, GRPO-style) broadcast to every token. The ratio is *not* clipped. The forward-KL penalty pulls the learner toward the rollout distribution; under bounded log-ratio, the variance of the importance weight is bounded, so the gradient estimate stays well-conditioned without the PPO clip. The usual reference-model KL to $\pi_{\text{ref}}$ can be kept on top for capability preservation.

In practice the KL is estimated with the single-sample log-ratio and $\beta$ is the only new hyperparameter.

## Why it matters

- **Unbiased per-token term.** The clip in PPO biases the gradient whenever it fires, which it does frequently in async rollouts. REINFORCE-K keeps the term unbiased.
- **No kernel tricks to make training behave.** PPO-clip async pipelines usually accrete workaround kernels (dual-clip, policy trust-region, token-level clipping) that are hard to reproduce. KL regularization is a one-line change to the loss.
- **Natural fit for [partial-rollouts](../systems/partial-rollouts.md).** Long-context async RL produces large staleness; penalizing KL to the rollout distribution scales with the staleness and so self-regulates without an explicit staleness mask.
- **Stable across two very different domains.** The paper reports stability on long-horizon tool-calling agents and on reasoning, which are the two regimes PPO-clip most often struggles with.

## Gotchas & tricks

- **$\beta$ is load-bearing.** Too small and the importance weights still blow up; too large and the policy cannot move off the rollout distribution. Needs sweeping per setup.
- **Forward KL vs reverse KL.** The method is specified with forward KL $(\pi_\theta \,\|\, \pi_{\text{rollout}})$; swapping to reverse KL changes the geometry and can admit mode-collapse. Keep the direction fixed.
- **Still needs a reference-model KL.** The rollout-KL is for variance control, not capability preservation. Drop $\pi_{\text{ref}}$ at your peril (reward hacking returns).
- **Benchmark deltas are not in the abstract.** The paper argues stability more than headline scores; expect reproduction notes before treating it as a drop-in GRPO replacement.

## Sources

- Paper: *REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling* — Hu, Zhang, Xu, Zhang, Jing, Zhang, Zou, Li, Kautz, Dong, NVIDIA, 2026, [arXiv 2612.27713](https://arxiv.org/abs/2612.27713).
- Related: *Proximal Policy Optimization Algorithms* — Schulman et al., 2017 — the clipped-ratio baseline.
- Related: *DeepSeekMath* — Shao et al., 2024 — GRPO, the on-policy baseline the method generalizes.
