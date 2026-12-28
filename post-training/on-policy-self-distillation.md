# On-Policy Self-Distillation
*Depth — distill from a stronger view of the same model/task onto student rollouts, framed as a transfer of privileged information.*

**TL;DR:** The student generates rollouts under its own policy. A teacher view — with some information the student can't see at inference (bigger model, oracle label, extra context, finer tokenization) — scores those same rollouts. The student is trained to match the teacher's logits on its *own* rollouts. *What Drives On-Policy Self-Distillation?* (2026) reframes this as **transfer of privileged information**: the signal comes from where teacher and student *epistemically contrast*, not from uniform imitation. The framing predicts which samples give the biggest student gains.

**Prereqs:** [fine-tuning/README](fine-tuning/README.md), [_rl](_rl.md), [rejection-sampling](rejection-sampling.md)
**Related:** [grpo](grpo.md), [reasoning/long-cot-rl](reasoning/long-cot-rl.md), [../case-studies/deepseek-r1.md](../case-studies/deepseek-r1.md)

---

## What it is

Three ingredients make a recipe **on-policy self-distillation**:

1. **On-policy data.** Rollouts are sampled from the current student policy, not from a static SFT corpus.
2. **A teacher with privileged information.** The teacher has access to something the student doesn't at test time: a larger checkpoint, the ground-truth label, a longer context, an oracle verifier, finer tokens, etc.
3. **Distillation loss on student rollouts.** The student is pushed to match teacher behavior *on its own rollouts*, typically by matching teacher logits (KL) or teacher labels (cross-entropy).

R1-style reasoning pipelines are a canonical instance: the student generates CoT; a stronger model (the teacher) is asked to answer the same prompts with full access to ground truth; the student imitates the teacher's answers on its own prompts.

## How it works

### Privileged information as the source of signal

The classical story — "the teacher is a bigger / more aligned model, distillation transfers that knowledge" — leaves open *which samples* carry useful signal. This paper's reframing: the gradient is proportional to *epistemic contrast* between teacher and student on each sample, i.e., how much the teacher's and student's predictive distributions diverge at the student-sampled trajectory.

- **Low divergence** → student and teacher agree. Almost no gradient. No update worth taking.
- **High divergence** → the teacher's privileged information disagrees with the student. Large update. The student learns what its privilege-blind view misses.

Formally, for a student $p_\theta$ and teacher $q$ on student rollouts $o \sim p_\theta$:

$$
\nabla_\theta \mathcal{L} = \mathbb{E}_{o \sim p_\theta} \!\left[ \nabla_\theta \,\mathrm{KL}(q(\cdot \mid o) \,\|\, p_\theta(\cdot \mid o)) \right]
$$

and the per-sample weight of the gradient scales with the KL — i.e., with epistemic contrast.

### Consequences for recipe design

- **Filter rollouts by teacher–student disagreement**, not by teacher reward alone. A correct teacher answer that the student already predicts contributes no gradient.
- **Weight the teacher's privilege.** The bigger the privileged gap, the stronger the signal. A teacher with marginal advantage (e.g., same model, slightly larger context) gives marginal signal.
- **On-policy sampling is non-negotiable.** Off-policy sampling (from an SFT dataset) misses the contrast-at-the-current-student structure.

### Explains previously contradictory results

Prior work reports on-policy self-distillation beats SFT *sometimes*, and loses *sometimes*. Under the privileged-information lens, the deciding factor is whether the teacher's privilege is (a) large and (b) properly targeted at the student's current failure modes. When both hold, on-policy wins; when the teacher's privilege is small or misaligned, SFT on a static corpus is cheaper and equally good.

## Why it matters

- **A principled design knob for post-training.** Teams running R1-style pipelines can now ask "what privileged info am I actually injecting, and is it targeted at the student's weaknesses?" instead of running the loop blind.
- **Cleaner than reward-model-based filtering.** Privileged-information contrast is a natural signal that doesn't require training an RM; the teacher *is* the RM, implicitly, with much more information than a scalar score.
- **Points at new teacher designs.** Dedicate teachers whose privilege is *targeted* (oracle access to one specific capability, e.g., unit tests) rather than generic-stronger.

## Gotchas & tricks

- **Beware teacher collapse.** If the teacher is just a larger version of the student with no actual privileged information (e.g., bigger base model, same context), on-policy self-distillation often degenerates to "the student slowly catches up on paragraph style" — low-value updates.
- **Pair with rejection sampling.** Filtering to high-contrast samples where teacher is additionally correct is strictly better than either alone.
- **Temperature matters.** Low student sampling temperature → modal rollouts → low diversity → low per-batch epistemic contrast. Warm up temperature to expose student uncertainty.
- **Don't double-count with RL reward.** If your reward already uses the teacher as a verifier (e.g., teacher-provided labels), you're mixing distillation and RL — valid, but you need to tune the two sources of signal separately.
- **Scales down nicely.** The lens applies equally well to tiny student / tiny privileged teacher setups. Useful for small-model reasoning distillation à la R1's small-model experiments.

## Sources

- Paper: *What Drives On-Policy Self-Distillation? From Privileged Information to Epistemic Contrast* — 2026 — [arXiv 2612.40749](https://arxiv.org/abs/2612.40749).
- Related: *Distilling the Knowledge in a Neural Network* — Hinton et al., 2015.
- Related: *DeepSeek-R1* — DeepSeek, 2025 — R1's small-model distillation pipeline is a widely-used instance.
