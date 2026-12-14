# Causal Self Forcing (CSF)
*Depth — distillation scheme that lets a causal teacher train a causal student in video generation.*

**TL;DR:** Distilling autoregressive (causal) video generators has long underperformed bidirectional-teacher distillation. Causal Self Forcing (CSF) closes the gap: the causal teacher scores the **student's own rollouts** under heavily noised context, so the student's prediction errors are masked out and the teacher's gradient stays valid on policy. The resulting few-step student beats strictly matched baselines *and* beats its own multi-step teacher.

**Prereqs:** [rejection-sampling](../post-training/rejection-sampling.md)
**Related:** [mtp](../pre-training/mtp.md)

---

## What it is

A distillation recipe for causal video diffusion models (think autoregressive next-frame generators built on top of a diffusion backbone, e.g. Wan2.2-5B). Standard recipes train a few-step student against a many-step teacher; when both are causal, the student drifts under its own rollout because the teacher's context was always clean.

CSF's fix: at each training step, (1) sample a trajectory under the **student**, (2) add heavy noise to the context the teacher sees before it scores that trajectory, (3) use the teacher's score as the supervision signal. The context noise is large enough that the student's small errors are indistinguishable from stochastic noise, so the teacher doesn't punish them.

## How it works

Let $x_{<t}$ be the past frames, $x_t$ the next frame. For each training step:

1. Roll out the student for $T$ frames to get $\hat{x}_{1:T}$.
2. For each $t$, form a noised context $\tilde{x}_{<t} = x_{<t} + \sigma \epsilon$, $\sigma$ large.
3. Teacher scores $(\tilde{x}_{<t}, \hat{x}_t)$ via its denoising objective.
4. Student loss = KL (or score-matching) between student and teacher on this noised-context score.
5. Student parameters update via standard distillation; teacher is frozen.

The noise schedule on context is the key knob — too little and the student still drifts under teacher critique; too much and the supervision collapses to unconditional generation. The paper tunes it per model via a short sweep.

## Why it matters

Causal video generators are what make **interactive** video possible — game engines, streaming world models, real-time VLAs. Bidirectional teachers distill well but their students inherit non-causal context needs (poor for interactive use). CSF makes causal students competitive, removing the main technical reason to prefer bidirectional teachers at all.

The authors report minute-long generation where few-step CSF students match or exceed much larger models — a material step toward real-time interactive video at consumer latency.

## Gotchas & tricks

- **Noise level is per-task.** Reuse the same $\sigma$ across teachers/datasets and performance degrades. Tune per setup.
- **Student rollouts must be on-policy.** Off-policy rollouts (from an older student) make the context-noising trick break down. Re-roll frequently.
- **Memory.** Student rollouts + teacher scoring on noised context roughly double GPU memory vs. clean distillation. Gradient checkpointing is usually necessary.
- **Not a free lunch for all AR distillation.** The context-masking argument is specific to settings where teacher error on noised inputs is dominated by stochastic variation. For discrete-token AR text LMs, it's unclear whether the same trick helps.

## Sources

- Paper: *Causal Teachers Beat Bidirectional Teachers in Interactive Video Model Distillation* — Ou et al., 2026 — arXiv:2611.38678.
- Prior art: *Self-Forcing* (video distillation with bidirectional teacher), *Diffusion Forcing* — on which CSF builds.
