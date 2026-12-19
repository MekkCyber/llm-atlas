# REINFORCE-K
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** An asynchronous-RL objective for LLM post-training that drops PPO's ratio clip and keeps **unclipped importance sampling**, adding a **forward-KL penalty** $\mathrm{KL}(\pi_{\mathrm{old}} \,\|\, \pi_\theta)$ instead. For bounded ratios, the KL bounds the importance-weight variance while the reward update stays unbiased — stable in off-policy / long-rollout regimes where PPO's clip silently discards the informative signal. Proposed by NVIDIA (2026) for long-horizon tool-calling and reasoning RL.

**Prereqs:** [ppo.md](./ppo.md), [_rl.md](./_rl.md), [grpo.md](./grpo.md)
**Related:** [reasoning/online-policy-mirror-descent.md](./reasoning/online-policy-mirror-descent.md), [../systems/partial-rollouts.md](../systems/partial-rollouts.md), [rlvr.md](./rlvr.md)

---

## What it is

Asynchronous RL for LLMs decouples the **rollout generator** from the **learner**: the generator keeps a slightly stale policy $\pi_{\mathrm{old}}$ while the learner updates $\pi_\theta$. The importance-sampling ratio $r_i = \pi_\theta(o_i|q) / \pi_{\mathrm{old}}(o_i|q)$ corrects for this staleness, but it has high variance — hence PPO's clip. REINFORCE-K keeps the unclipped ratio and controls variance with a regularizer on the policy *itself*, not on the surrogate loss.

## How it works

The REINFORCE-K objective per prompt $q$ and group $\{o_i\}$:

$$
J(\theta) = \mathbb{E}\!\left[\frac{1}{G}\sum_i r_i(\theta) \cdot A_i\right] \;-\; \beta \cdot \mathbb{E}\big[\,\mathrm{KL}(\pi_{\mathrm{old}} \,\|\, \pi_\theta)\,\big]
$$

with $A_i$ computed group-relative (GRPO-style). Two features differ from PPO:

1. **No clip, no min.** The ratio $r_i$ is used as-is.
2. **Forward KL** (not reverse, as in GRPO). Forward KL $\mathrm{KL}(\pi_{\mathrm{old}} \,\|\, \pi_\theta)$ puts mass where $\pi_{\mathrm{old}}$ has mass — exactly the direction that bounds the IS variance for bounded ratios. The authors prove this: when $r_i \le R_{\max}$ almost surely, $\mathrm{Var}[r_i]$ is bounded by $\beta^{-1} \cdot \mathrm{KL}(\pi_{\mathrm{old}} \,\|\, \pi_\theta)$ up to constants.

In practice, the forward KL is estimated per-token using the usual $\log \pi_{\mathrm{old}} - \log \pi_\theta$ single-sample estimator (with the sign flipped relative to the reverse KL most codebases use for the anchor-to-reference term).

## Why it matters

PPO's clip was designed for symmetric on-policy updates with small per-step drift. Async rollouts in large-scale RL — DeepSeek-R1-style, Kimi-K1.5-style — routinely produce ratios the clip discards entirely, which silently drops the gradient signal. REINFORCE-K is a principled alternative: still a trust region, but one that's enforced via a soft penalty whose relationship to IS variance is explicit. In the authors' tests, this gives stable training where PPO-clip runs stall or oscillate.

The method is orthogonal to the GRPO group baseline — you can combine them, and the paper does.

## Gotchas & tricks

- **Forward vs reverse KL:** REINFORCE-K's $\mathrm{KL}(\pi_{\mathrm{old}} \,\|\, \pi_\theta)$ is *distinct* from the anchor-to-reference KL $\mathrm{KL}(\pi_\theta \,\|\, \pi_{\mathrm{ref}})$ most pipelines already carry. Keep both if you want both effects.
- **$\beta$ selection** matters more than in PPO: too small ⇒ unstable, too large ⇒ slow learning. The paper provides a schedule tied to measured ratio variance.
- **Sequence-level vs token-level** application: the proof is cleanest at the sequence level, but token-level implementation is cheaper and seems to work.
- **Bounded ratios** assumption: pathological outliers can still blow things up. Combine with a soft ratio cap (not a clip) if your batches are very stale.

## Sources

- Paper: *REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling* — Hu, Zhang, Xu, et al., NVIDIA, 2026 — [arXiv:2612.27713](https://arxiv.org/abs/2612.27713).
