# On-policy distillation
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A distillation recipe where the **student samples its own rollouts** and is trained to match a **teacher's full-vocabulary distribution** on those samples under **reverse KL**. Unlike off-policy distillation (student trained on teacher's samples), on-policy distillation targets the student's actual output distribution — fixing the exposure-bias gap that plagues sequence-level distillation. Popularized at scale by Uni-MOPD (2026), which combines on-policy distillation with a **training-free merge** of specialist teachers as the student's starting point.

**Prereqs:** [_post-training.md](./_post-training.md), [_rl.md](./_rl.md)
**Related:** [grpo.md](./grpo.md), [rejection-sampling.md](./rejection-sampling.md), [model-souping.md](../pre-training/model-souping.md)

---

## What it is

Classical distillation trains the student on sequences sampled from the teacher. The distributional mismatch between teacher-sampled contexts (seen at training) and student-sampled contexts (seen at inference) causes well-known exposure-bias problems.

On-policy distillation fixes this by **sampling from the student**:

$$
\mathcal{L} = \mathbb{E}_{x \sim \pi_{\text{student}}}\left[ D_{\text{KL}}\!\left( \pi_{\text{teacher}}(\cdot \mid x) \,\|\, \pi_{\text{student}}(\cdot \mid x) \right) \right]
$$

Two defining features: rollouts come from the current student policy; the KL is **reverse** (teacher as the reference) and computed **over the full vocabulary**, not just the teacher's sampled tokens.

## How it works

Three stages, as instantiated by Uni-MOPD:

1. **Strong start via merging.** For specialist teachers that share one base model, initialize the student from an **equal-weight merge** (model soup) of the specialists. No training, but the student starts closer to a generalist of the specialists than the base model is.
2. **Rollout from the student.** On each training step, sample sequences (or prompts drawn uniformly across domains) and generate with the current student.
3. **Full-vocabulary reverse KL.** For each student token position, compute the teacher's logit distribution over the full vocabulary and apply the KL loss. Backprop through the student only.

Uniform domain sampling prevents any one specialist's domain from dominating. Full-vocabulary KL (vs top-$k$) matters when the student's distribution and the teacher's disagree on tails — the signal is in the disagreement.

## Why it matters

- **Fixes exposure bias.** Training on the student's own distribution stops the train/test mismatch that classical distillation suffers from.
- **Compositional with merging.** Uni-MOPD shows merging solves "which teacher dominates?"; short on-policy distillation then patches what merging degrades. Beats off-policy multi-teacher distillation at the same budget and trains 3.3× faster than the Open-MOPD baseline.
- **Same primitive as RL.** The infrastructure (rollout generation, per-step gradient from a scalar/dense signal) is identical to RL — on-policy distillation fits naturally into an RL stack.
- **Also used in MiniMax-M4.** The same day's MiniMax-M4 tech report uses multi-teacher on-policy distillation to merge domain-specialized RL experts back into a single model.

## Gotchas & tricks

- **Reverse KL is mode-seeking.** The student concentrates on modes the teacher endorses rather than covering the teacher's full support. Usually what you want; occasionally hurts diversity.
- **Full-vocabulary KL is expensive.** Each student token position needs the teacher's full logits. In practice, teacher logits are cached per prompt or truncated to top-$k$ with a large $k$ (~1000) for cost reasons.
- **Student needs to be non-degenerate.** If the student's distribution has already collapsed (e.g. after bad RL), on-policy sampling produces useless rollouts. Warm-starting from the merge avoids this.
- **Short budget suffices.** Uni-MOPD reports strong results from a short distillation phase; longer runs show diminishing returns because reverse KL is zero where student and teacher agree.

## Sources

- Paper: *Strong Starts, Simple Recipes: Unified Multi-Teacher On-Policy Distillation from Multimodal Specialists* — 2026 — [arXiv:2611.34397](https://arxiv.org/abs/2611.34397) — introduces Uni-MOPD.
- Paper: *MiniMax-M4: Scaling Model Intelligence Under Compute Constraints* — MiniMax, 2026 — [arXiv:2612.11484](https://arxiv.org/abs/2612.11484) — uses multi-teacher on-policy distillation to merge RL domain experts.
