# Nesterov Policy Optimization (NPO)

*Depth — a mirror-descent RL algorithm that regularizes toward a Nesterov-averaged anchor, built for async off-policy LLM training.*

**TL;DR:** NPO is a ratio-free mirror-descent surrogate where the **anchor policy** is a Nesterov-style slow moving average of the training policy (EMA plus lookahead). Rollouts can be stale and asynchronous, and training can run in FP4 — conditions under which GRPO and score-centering variants collapse (task accuracy drops, general-text perplexity drifts). NPO prevents that collapse while improving task accuracy and keeping the base model's general perplexity intact.

**Prereqs:** [_rl](_rl.md), [grpo](grpo.md), [online-policy-mirror-descent](reasoning/online-policy-mirror-descent.md)
**Related:** [rlvr](rlvr.md), [_post-training](_post-training.md)

---

## What it is

A policy-optimization algorithm for LLM RL, derived from Policy Mirror Descent. The distinguishing choice: the **anchor** against which updates are regularized is not a frozen per-iteration snapshot (as in [Kimi's mirror-descent](reasoning/online-policy-mirror-descent.md)), but a **Nesterov-updated moving average**:

- Slow EMA of parameters damps short-term drift.
- A lookahead term tracks the current policy so the anchor does not lag behind.

The loss is still a ratio-free $\ell_2$ regression on $\log(\pi_\theta / \pi_{\text{anchor}})$ against the centered reward, so there is no importance-ratio clipping as in PPO/GRPO.

---

## How it works

### The anchor update

If $\theta_t$ is the training parameter and $\phi_t$ is the anchor:

$$
\phi_{t+1} = (1 - \alpha) \, \phi_t + \alpha \, \theta_t + \beta \, (\theta_t - \theta_{t-1})
$$

The first two terms are a standard EMA; the third is the Nesterov lookahead (gradient-free form) that keeps the anchor from falling behind during fast-moving updates. $\alpha$ is small (e.g. 0.01), $\beta$ is a lookahead weight.

### The surrogate loss

With $k$ rollouts per prompt, mean reward $\bar r$, and anchor $\pi_\phi$:

$$
L(\theta) = \mathbb{E}\!\left[\left(r - \bar r - \tau \log \tfrac{\pi_\theta}{\pi_\phi}\right)^2\right]
$$

The $\ell_2$ term regularizes toward the moving anchor. Compared to [Kimi mirror descent](reasoning/online-policy-mirror-descent.md), the anchor is $\pi_\phi$ (moving), not $\pi_{\theta_i}$ (frozen per iteration).

### Why this helps async off-policy

Stale rollouts are drawn from a policy somewhere between $\theta_{t-k}$ and $\theta_t$. A frozen-per-iteration anchor can be stale relative to those rollouts, making the regression target noisy; a moving anchor tracks that mixture and keeps the regularization well-posed.

### Reported results

- **No collapse** under FP4 asynchronous training on reasoning and multi-environment agentic RL benchmarks, where GRPO and Score-Centering variants collapse.
- **Substantial task-accuracy gains** over strong off-policy baselines.
- **General-text perplexity stays close to the base model** — important because reasoning RL often spikes it.

Code at `github.com/callsys/NPO`.

## Why it matters

- **Production RL is async and low-precision.** Frontier RL stacks use async rollouts and often FP4/FP8 math. GRPO and Score-Centering break here; NPO is one of the first algorithms derived explicitly for this regime.
- **Ratio-free.** The $\ell_2$ regularizer absorbs the off-policy trust region, so there is no PPO-style clip to tune.
- **Cheap to drop in.** The Nesterov anchor is a weight-space EMA plus lookahead — no extra model, no new rollout step.

## Gotchas & tricks

- **Nesterov constants interact with the EMA decay.** Too much lookahead chases noisy per-step gradients; too little turns NPO into Kimi-style mirror-descent with a slow frozen anchor.
- **Perplexity drift still needs monitoring.** The paper reports "close to base" perplexity; close is not identical, and specific domains can drift more than the aggregate.
- **No value network — same as GRPO.** Credit assignment is still per-response, not per-token.
- **Anchor update needs to resist optimizer resets.** Unlike per-iteration mirror-descent, the anchor is continuous; carrying Adam state across is expected, not reset.
- **Reward-centering ($r - \bar r$) is unchanged.** NPO replaces the KL anchor structure, not the reward estimator.

## Sources

- Paper: *Nesterov Policy Optimization* — Jiang, Jia, Wu, Cheng, Lv, Peng, Huang, Dong, Cui, Wei, Microsoft Research, 2026, [arXiv 2612.41057](https://arxiv.org/abs/2612.41057).
- Paper: *Kimi k1.5* — Moonshot AI, 2025, [arXiv 2501.12599](https://arxiv.org/abs/2501.12599) — the mirror-descent baseline NPO modifies.
- Paper: *DeepSeekMath* — Shao et al., 2024, [arXiv 2402.03300](https://arxiv.org/abs/2402.03300) — introduces [GRPO](grpo.md).
- Code: `github.com/callsys/NPO`.
