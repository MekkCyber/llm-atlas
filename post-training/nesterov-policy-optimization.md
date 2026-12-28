# Nesterov Policy Optimization (NPO)
*Depth — import Nesterov look-ahead into policy-gradient RL for LLMs.*

**TL;DR:** Classical Nesterov momentum ("take the momentum step first, *then* measure the gradient") gives convex optimization a provable constant-factor speedup over plain momentum. NPO (Microsoft, 2026) transplants that idea into policy gradient / PPO / GRPO for RL with verifiable rewards: rather than evaluate the policy gradient at the *current* policy $\pi_\theta$, evaluate it at a look-ahead policy obtained by extrapolating recent momentum, then update $\theta$ with that gradient. Reported: faster convergence, higher plateau, and reduced forgetting on reasoning-RL benchmarks.

**Prereqs:** [ppo](ppo.md), [grpo](grpo.md), [rlvr](rlvr.md), [_rl](_rl.md)
**Related:** [reasoning/long-cot-rl](reasoning/long-cot-rl.md), [reasoning/online-policy-mirror-descent](reasoning/online-policy-mirror-descent.md)

---

## What it is

Policy gradient's workhorse step is:

$$
\theta_{t+1} = \theta_t + \eta \, \widehat{\nabla}_\theta J(\pi_{\theta_t})
$$

NPO replaces the gradient *measurement point* with an extrapolated policy:

$$
\tilde{\theta}_t = \theta_t + \mu (\theta_t - \theta_{t-1}) \qquad \theta_{t+1} = \theta_t + \eta \, \widehat{\nabla}_\theta J(\pi_{\tilde{\theta}_t})
$$

where $\mu \in [0.8, 0.99]$ is a look-ahead coefficient analogous to momentum. The direction is set by *where you're going*, not *where you are*. Same idea as Nesterov's accelerated gradient, applied to the policy.

## How it works

### Look-ahead via importance weighting

For LLM RL with PPO/GRPO-shaped objectives, you cannot literally change the sampler mid-step — rollouts are expensive. NPO implements the look-ahead via importance sampling: the rollouts come from $\pi_{\theta_t}$ (or $\pi_{\theta_{\text{old}}}$) as usual, but the surrogate objective is evaluated with the ratio

$$
r_t^{\text{NPO}}(\theta) = \frac{\pi_{\tilde{\theta}_t}(o \mid q)}{\pi_{\theta_{\text{old}}}(o \mid q)}
$$

and the PPO clip is computed around 1 relative to this *look-ahead* ratio. The gradient flows back into $\theta_t$ via the chain rule through the extrapolation.

### Objective

The resulting NPO-GRPO objective is:

$$
J_{\text{NPO}}(\theta) = \mathbb{E}_{q, \{o_i\} \sim \pi_{\theta_{\text{old}}}} \!\left[ \frac{1}{G} \sum_i \min( r_i^{\text{NPO}}(\theta) A_i, \; \mathrm{clip}(r_i^{\text{NPO}}(\theta), 1-\epsilon, 1+\epsilon) A_i ) \right] - \beta \cdot \mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})
$$

with $A_i$ the standard GRPO group-relative advantage. The KL is still measured against the true current policy, not the look-ahead — the look-ahead is a gradient-measurement trick, not a new target.

### Practical interpretation

If recent updates have consistently moved $\theta$ in a direction, NPO anticipates that drift and applies the correction one step ahead. On trajectories where convergence is monotonic, this skips wasted intermediate steps. On noisy trajectories, excessive $\mu$ overshoots — hence the tuning range.

## Why it matters

- **A principled, drop-in modification to the modern RLVR stack.** GRPO + rule-based rewards is now the default for reasoning-model post-training. Any technique that converges faster and drops into the same objective is immediately interesting.
- **Reduced catastrophic forgetting.** The paper's forgetting-decomposition figure suggests NPO's look-ahead stabilizes the policy's low-probability tails better than raw momentum, which matters for keeping pre-RL capabilities during long RL runs.
- **Connects LLM RL to convex-opt lineage.** Online policy mirror descent brought one classical result (mirror descent) into LLM RL; NPO brings another (Nesterov acceleration). Expect more of this thread.

## Gotchas & tricks

- **$\mu$ interacts with PPO $\epsilon$.** Look-ahead can push the ratio outside the clip band more often. Keep $\epsilon$ at the GRPO default (0.2) and tune $\mu$ conservatively (0.8 → 0.95); pushing $\mu$ above ~0.97 is usually unstable.
- **Needs log-prob caching from $\pi_{\theta_t}$ and $\pi_{\theta_{t-1}}$.** The extrapolation needs both sides of the difference. Memory overhead is one extra set of per-token log-probs per micro-batch.
- **Doesn't help if gradients are already noise-dominated.** NPO accelerates when the update direction is stable. On a sparse-reward problem where every group has $\sigma_r \approx 0$, there's no direction to accelerate.
- **Not a free lunch for off-policy drift.** Multiple inner optimization steps per rollout batch compound the look-ahead and the standard ratio drift; keep the inner-step count small (1–2).
- **Interacts with model merging / souping.** Any post-training pipeline that averages checkpoints (see [../pre-training/model-souping.md](../pre-training/model-souping.md)) should average the *actual* policy $\theta_t$, not the look-ahead $\tilde{\theta}_t$.

## Sources

- Paper: *Nesterov Policy Optimization* — Jiang, Jia, Wu, et al., Microsoft Research, 2026 — [arXiv 2612.41057](https://arxiv.org/abs/2612.41057).
- Background: *Proximal Policy Optimization Algorithms* — Schulman et al., 2017.
- Background: *DeepSeekMath / GRPO* — Shao et al., 2024.
- Background: *A Method for Solving the Convex Programming Problem with Convergence Rate $O(1/k^2)$* — Nesterov, 1983.
