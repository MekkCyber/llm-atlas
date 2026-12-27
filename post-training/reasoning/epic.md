# EpiC — Epistemic Contrastive Self-Distillation
*Depth — verifier-free self-distillation that contrasts a deliberative vs. direct context on the same frozen model, grounded in the "Epistemic Contrast Law."*

**TL;DR:** The effectiveness of on-policy self-distillation hinges not on whether the teacher's privileged context *contains the correct answer*, but on **how much more the teacher reflects than the student does**. EpiC turns this observation into an algorithm: sample a deliberative-context pass and a direct-context pass from the **same frozen model**, and distill the contrast — no verifiers, no reference solutions, no bigger teacher.

**Prereqs:** [long-cot-rl](long-cot-rl.md), [prm](prm.md), [rlvr](../rlvr.md)
**Related:** [cot-reward-model](../cot-reward-model.md), [rejection-sampling](../rejection-sampling.md)

---

## What it is

Self-distillation algorithms often use a "teacher" view with privileged information (extra context, scratchpad, retrieved docs) and a "student" view without it. Standard framing: the teacher is a better learner because it sees more. EpiC reframes:

> The teacher is better not because it *knows* more but because it *thinks* more — specifically, it burns more reflective compute on the same problem.

The paper calls this the **Epistemic Contrast Law**: self-distillation gains scale with the gap in deliberative output between teacher and student, holding the underlying model and data constant.

EpiC exploits the law by deriving teacher and student from the **same model** at inference: one context prompts for deliberation (scratchpad, "think step by step," long CoT), the other is direct. The model distills from the contrast.

## How it works

For a frozen base model `M` and input `x`:

1. **Deliberative pass**: sample `y_T ~ M(x; context = deliberate)`, e.g. with a long-CoT system prompt or an extended scratchpad.
2. **Direct pass**: sample `y_S ~ M(x; context = direct)`, matched decoding settings, no scratchpad.
3. **Contrast objective**: minimize a divergence `D(π_student || π_teacher)` on the shared completion tokens, treating `y_T`'s distribution as the target.

No verifier is called. No reference answer is needed. The signal comes entirely from the Epistemic Contrast between the two forward passes.

## Why it matters

- **Verifier-free reasoning gains**: EpiC is reported to improve reasoning across six models and four training settings, with gains transferring to out-of-domain science, logic, and coding benchmarks.
- **Explains a lot of SFT-only reasoning results**: much of the published SFT-reasoning literature uses self-generated rationales with no verifier. If the Epistemic Contrast Law holds, their gains come from this contrast, not from the rationales being correct.
- **Cheap**: a single frozen model, no reward model, no verifier infrastructure. Compare with RLVR, which needs a verifier and rollouts.
- **Composes with RL**: EpiC-style data is plausibly a useful bootstrap *before* RLVR, particularly for domains without clean verifiers.

## Gotchas & tricks

- The "deliberative" context must induce **actual extra reflection**, not just longer output. Surface-level verbosity increases without added reasoning hurt the signal.
- Decoding mismatches between teacher and student (temperature, top-p) can leak into the contrast — keep them aligned except for the context.
- Gains plateau when the base model's deliberative pass is no better than its direct pass; useful signal depends on the model having headroom to reflect.
- Works best on reasoning benchmarks where reflection helps (math, logic, coding); gains are smaller on knowledge-recall tasks.

## Sources

- Paper: *What Drives On-Policy Self-Distillation? From Privileged Information to Epistemic Contrast* — anonymous, 2026 — https://arxiv.org/abs/2612.40749
- Background: on-policy distillation / self-training — Agarwal et al., 2023; Zelikman et al. (STaR), 2022
