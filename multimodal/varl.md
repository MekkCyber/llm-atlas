# VaRL — Value-assisted RL for Diffusion
*Depth — learn a differentiable local approximation of "what the current policy's remaining denoising steps would do" so a reward on the final sample can be backpropagated through a short, local path.*

**TL;DR:** Aligning diffusion/flow models with scalar rewards has historically meant either (a) backpropagating through the full denoising chain (expensive, unstable) or (b) policy-gradient variants with high variance. VaRL trains a **value head** that locally approximates the policy's own future rollouts, closes the gradient over just that short approximation, and refreshes the head against real rollouts. The reward gets a clean, low-variance gradient without unrolling the full chain. Reported gains on FLUX.1-dev (HPSv2.1 and GenEval) and Wanx-T2V-14B (preference win rates), plus competitive 4- and 8-step generators from weight-averaging the trained teacher and student.

**Prereqs:** [../post-training/ppo.md](../post-training/ppo.md), [../post-training/_rl.md](../post-training/_rl.md)
**Related:** [_diffusion-post-training.md](./_diffusion-post-training.md) · [../post-training/_rewards.md](../post-training/_rewards.md)

---

## What it is

A post-training method for diffusion and rectified-flow models. The core object is a **value head** $V_\phi(x_t, t)$ that estimates "if this policy continues denoising from latent $x_t$ at timestep $t$, what reward will the final sample get?" — specifically the *current* policy, not a reference.

The gradient enters the chain at a short window: compute reward on the final sample during a rollout; then, at a chosen midway step, use the value head's prediction as the backprop target instead of unrolling the remaining steps.

## How it works

1. **Rollout.** Sample a denoising trajectory $(x_T, x_{T-1}, \ldots, x_0)$ from the current policy. Compute reward $R$ on $x_0$ (HPSv2.1, GenEval, human-preference RM, etc.).
2. **Value regression.** Fit $V_\phi(x_t, t)$ against $R$ on sampled $(x_t, t)$ pairs from the trajectory. Only recent rollouts are used so the value head tracks the current policy rather than historical ones.
3. **Policy update.** At each training step, pick a window of timesteps (not the full chain). The gradient into the policy is $\nabla_\theta V_\phi(f_\theta(x_t), t-1)$ — reward signal propagated through one local policy step, with $V_\phi$ supplying the "rest of the chain."
4. **Weight averaging.** Averaging the trained-teacher and student policies yields few-step (4- and 8-step) generators that are competitive without a separate distillation run.

This is the diffusion analog of "short-horizon policy gradient with a learned value baseline" from classical RL — but the baseline here is also the *target* that the gradient flows into.

## Why it matters

- **Sidesteps full-chain backprop.** Long chains are the central engineering problem of diffusion RL; VaRL replaces most of the chain with a learned function.
- **Lower variance than pure policy-gradient methods.** The value head absorbs stochasticity from the rest of the denoising trajectory.
- **Local gradient path.** The policy update touches only a short window per step, which keeps optimizer memory manageable even for large video models like Wanx-T2V-14B.
- **Free few-step generators.** Weight-averaging the teacher and student at the end of training gives distilled 4- and 8-step samplers without a separate distillation stage.

## Gotchas & tricks

- **Value head must track the current policy, not past policies.** Stale value estimates bias the policy update toward older behavior. Refresh often from recent rollouts; discard old ones.
- **Reward-source drift.** If the reward is a learned preference model (HPSv2.1 etc.), reward hacking of the preference model will show up as $V_\phi$ scores rising while qualitative human preference doesn't. Hold out a human-eval slice.
- **Window size is a tradeoff.** Too short → the value head carries all the credit and the policy signal is weak; too long → chain unroll cost returns. Start with a few steps.
- **Diffusion vs flow.** The same approach adapts to rectified-flow models with minimal changes — the timestep structure is different but the value-head interface is the same.
- **Interacts with CFG scales.** Classifier-free guidance scales at sampling time differ from training-time distributions. The paper handles this; naive transfers do not.

## Sources

- Paper: *VaRL: Value-assisted Reinforcement Learning for Diffusion Post-Training* — Guo, Wu, Nie, Ye, Cao, Zhang, Ye, Liu, Gao, Wang, Ponce, Yu — ByteDance Seed, 2026, arXiv 2611.40610.
- Related: [_diffusion-post-training.md](./_diffusion-post-training.md) (sibling methods).
