# On-Policy Distillation

*Depth — student learns from its own rollouts, with the teacher scoring every token.*

**TL;DR:** On-policy distillation trains a *student* language model on its *own* generated rollouts, with a *teacher* model providing per-token supervision (probabilities, per-token rewards, or advantages). Unlike offline distillation (student imitates teacher's outputs), the student is both the sampler and the student — teacher supervision is layered on top. In the async regime, rollouts are produced by a lagged copy of the student, which causes "staleness" that destabilizes training unless the advantage baseline is set carefully. LiveOPD (2026) shows that mixing the *current* student probability into the baseline (α=1) removes the instability, enabling KV-cache reuse and 2.2–6× faster training.

**Prereqs:** [_rl.md](_rl.md), [ppo.md](ppo.md), [grpo.md](grpo.md)
**Related:** [reasoning/long-cot-rl.md](reasoning/long-cot-rl.md) · [../systems/partial-rollouts.md](../systems/partial-rollouts.md) · [rejection-sampling.md](rejection-sampling.md)

---

## What it is

A post-training recipe halfway between RL and supervised distillation:

- **From RL:** the student generates its own rollouts (on-policy), gets a per-trajectory or per-token signal, and takes policy-gradient-style steps.
- **From distillation:** the signal is *the teacher's judgment*, not a rule-based reward. Teacher provides token-level probabilities, log-probs, or scalar rewards for each token the student generated.

The student optimizes a loss that combines its own policy gradient with per-token teacher supervision. In its simplest form this looks like KL-to-teacher on sampled rollouts (one-step cousin of standard knowledge distillation); more elaborate variants use the teacher as an advantage estimator or reward model.

Compared to vanilla RL from scratch, on-policy distillation benefits from the teacher's dense per-token signal (variance reduction, no reward hacking). Compared to offline distillation on teacher rollouts, the student learns *on its own distribution* — which matters because distribution mismatch between teacher samples and student samples is a known failure mode.

## How it works

Standard loop (async version):

1. **Rollout worker** runs a lagged copy of the student policy $\pi_{\theta_{\text{old}}}$, generating completions for sampled prompts.
2. **Teacher scorer** scores each token of each rollout with the frozen teacher — e.g., teacher log-prob, or a per-token reward model, or a Q-value estimate.
3. **Learner** receives (prompt, rollout, teacher-scores) tuples. For each token, compute an advantage $A_t$ using a baseline $b_t$, and apply a PPO-style or GRPO-style update:

   $$
   L = -\mathbb{E}\!\left[\, \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} \cdot A_t \,\right] + \beta \cdot \mathrm{KL}(\pi_\theta \,\|\, \pi_{\text{ref}})
   $$

4. **Advantage freshness choice (LiveOPD).** The baseline is parameterized as a mix:

   $$
   b_t = \alpha \cdot \log \pi_\theta(a_t \mid s_t) + (1 - \alpha) \cdot \log \pi_{\theta_{\text{old}}}(a_t \mid s_t)
   $$

   LiveOPD finds that **α = 1** — i.e., always use the *current* student probability as the baseline, even on stale rollouts — removes the instability caused by rollout staleness.

### Why α = 1 stabilizes training

With α = 1 the baseline tracks the current policy, so the advantage is zero-centered under the current distribution regardless of rollout age. The score-function trick stays unbiased, and truncation issues (long rollouts with stale probability ratios) stop mattering because the baseline absorbs the drift.

In LiveOPD's experiments, α = 1 lets the learner reuse the rollout worker's cached KV states (no need to recompute probabilities), giving **~2.2× speedup on math and ~6× on 64k-context agent tasks** with no accuracy loss.

## Why it matters

- **Async is the only practical regime at scale.** Waiting for the student to finish a rollout before taking a gradient step wastes compute at frontier scale. Async means the rollout worker, scorer, and learner all run continuously — but you pay with staleness.
- **Advantage freshness is the right lever.** Previous work tried to re-sync by recomputing probabilities (expensive) or clipping harder (slower convergence). LiveOPD identifies the baseline parameter as the actual free variable and shows α = 1 solves it.
- **Beyond distillation.** The advantage-freshness framing extends to async GRPO/PPO in general: wherever a stale rollout is scored under a newer policy, mixing the baseline toward the current policy should help.
- **Compatible with partial rollouts.** Because the baseline tracks the current policy, you can resume partial rollouts (standard in long-context agent tasks) without re-syncing probabilities.

## Gotchas & tricks

- **"On-policy distillation" is a cluster of recipes, not one.** Teacher supervision can be: full KL on token distributions, log-prob imitation, per-token reward model, pairwise ranking inside a group. The advantage-freshness fix applies to all of them that use a baseline.
- **α < 1 is not necessarily wrong.** The paper identifies α = 1 as *stable*; smaller α can be useful when the student is very close to the rollout policy (tight sync regimes). The instability only kicks in when staleness is large.
- **Watch for truncation.** Very long rollouts amplify any probability-ratio drift; even with α = 1, keep an eye on the effective number of unclipped tokens per batch.
- **Teacher quality matters more than teacher size.** On-policy distillation benefits from teachers that are *well-calibrated* per-token, not just strong on final-answer accuracy. A calibrated 7B teacher often beats a confident 70B one.
- **Can be combined with rule-based rewards.** Many production recipes mix teacher per-token signals with a terminal rule-based reward (RLVR). The advantage freshness fix is agnostic to the signal source.

## Sources

- Paper: *LiveOPD: Advantage Freshness Governs Stability in Asynchronous On-Policy Distillation* — Sang, Xu, Zhou, Zeng, 2026 — [arXiv:2612.42984](https://arxiv.org/abs/2612.42984)
- Related: *DeepSeek-R1* distillation experiments — offline distillation baseline this contrasts with.
- Related: *Online Policy Mirror Descent* — Kimi k1.5 — shares the "current-policy-aware" motivation.
