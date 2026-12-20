# REINFORCE-K
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A policy-gradient objective for asynchronous RL that keeps importance-sampling ratios **unclipped** and adds a **forward-KL penalty** from the learner back to the rollout engine's recorded probabilities. For bounded log-ratios this bounds the variance of the IS estimator while keeping each token's reward update unbiased — a cleaner alternative to PPO-style clipping or sample-masking when the learner and the rollout engine drift apart.

**Prereqs:** [ppo.md](./ppo.md), [grpo.md](./grpo.md), [_rl.md](./_rl.md)
**Related:** [rlvr.md](./rlvr.md), [../systems/partial-rollouts.md](../systems/partial-rollouts.md)

---

## What it is

Asynchronous RL post-training decouples rollouts (fast, batched, on an inference engine like vLLM/SGLang) from learner updates (on a training stack). The two see different token probabilities for the same sampled trajectory: weight versions drift ("policy lag"), and inference kernels differ from training kernels even at the same weights. The textbook fix is importance sampling,

$$
\hat{g} = \sum_t \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{engine}}(a_t\mid s_t)}\,\nabla_\theta \log \pi_\theta(a_t\mid s_t)\,\hat{A}_t,
$$

but raw ratios blow up variance. PPO clips them; sample-mask variants drop high-ratio tokens. Both bias the gradient. Trainer-inference invariance (TIS) keeps IS exact by making the training stack bit-match the engine — expensive to implement and still weak against weight lag. REINFORCE-K keeps IS unclipped and controls variance through a *regularizer* instead.

## How it works

Add a per-token forward-KL penalty from the learner back to the recorded engine distribution:

$$
\mathcal{L}(\theta) = -\mathbb{E}\!\left[\sum_t \frac{\pi_\theta}{\pi_{\mathrm{engine}}}\,\log\pi_\theta(a_t\mid s_t)\,\hat{A}_t\right] + \beta\,\mathbb{E}\!\left[\sum_t D_{\mathrm{KL}}\!\bigl(\pi_{\mathrm{engine}}\,\|\,\pi_\theta\bigr)\right].
$$

- **Direction matters.** Forward-KL `D_KL(engine || learner)` penalizes the learner for putting *low* mass where the engine put high mass — exactly the regime where IS ratios explode.
- **Unbiasedness.** The IS reward term keeps its usual unbiased interpretation per token; the KL term is a known-direction regularizer.
- **Bounded ratios.** If the log-ratio is bounded on the trajectory, the forward-KL penalty bounds the variance of the IS estimator (paper gives the formal statement).

Implementation is a drop-in on top of GRPO/PPO rollout code: compute per-token `log π_θ / π_engine` (both on recorded prompts) and add the KL term. No kernel surgery, no masks.

## Why it matters

Async RL is the production regime for agentic post-training: long tool-use trajectories, slow envs, and asymmetric batch economics make synchronous RL impractical. Prior options force a tradeoff between exactness (TIS, hard to ship) and stability (clip/mask, biased). REINFORCE-K is the first simple objective that keeps IS unbiased **and** stays stable at large policy lag. It has been reported to let a 9B dense model keep training where sample-mask collapsed, and to give the best held-out result on a 35B MoE long-horizon agent.

## Gotchas & tricks

- The KL coefficient β needs tuning; too small reproduces IS blow-up, too large collapses the learner toward the engine.
- Works with both GRPO-style group baselines and PPO-style value baselines; the IS/KL changes are orthogonal.
- Still requires the engine to **record** the sampling probabilities per token at rollout time — ensure the inference stack logs them.
- Does *not* remove weight-lag bias entirely under extreme staleness; combine with a soft rollout-freshness cap.

## Sources

- Paper: *REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling* — Hu, Zhang, Xu, Zhang, Jing, Zhang, Zou, Li, Kautz, Dong (NVIDIA, 2026) — [arXiv:2612.27713](https://arxiv.org/abs/2612.27713).
