# Distributional Trajectory Regression (DTR)
*Depth — a single-stage diffusion distillation framework that applies trajectory and distribution supervision to the same on-policy student states.*

**TL;DR:** Diffusion distillation usually runs in two stages: trajectory-matching first (train the student to reproduce the teacher's denoising path), then distribution-matching (adversarial or score-based). DTR fuses them: one forward pass through the student per step; both losses evaluated at the *student's* states, not the teacher's. A **parameterised fake score** prevents the distribution-mixing failure mode of pure distribution matching. In AnyFlow 2.0 (NVIDIA 2026) DTR reports SOTA data-free distillation across text-to-image, text-to-video, and omnimodal models from **5.6B → 33B**, and produces better trajectory initialisation for downstream autoregressive video world models and streaming generative rendering.

**Prereqs:** *(none — assumes diffusion basics)*
**Related:** *(none yet — would relate to a future `multimodal/_diffusion-distillation.md`)*

---

## What it is

DTR is a loss function + training recipe for distilling a many-step teacher diffusion model into a few-step student, without requiring paired teacher outputs or auxiliary data.

## How it works

For each student state `z_t`:

```
# One student forward
z_hat = student(z_t)

# Trajectory loss: match where the teacher would go from this state
L_traj = || teacher_step(z_t) - z_hat ||^2

# Distribution loss: student output should match target distribution at step t
# via a learned "fake score" s_phi
L_dist = score_matching(z_hat, s_phi)

# Update student and s_phi jointly
L = L_traj + lambda * L_dist
```

Two design choices make this stable:

- **On-policy states.** Both losses are evaluated at *student* states `z_t = student_rollout(t)`, not teacher-generated states. This removes the exposure-bias gap that two-stage pipelines re-introduce during adversarial finetuning.
- **Parameterised fake score** `s_phi`. A separate small network learns the score of the *current student's output distribution*. Distribution matching pulls the student toward the target while `s_phi` tracks the student's shifting distribution, avoiding the "distribution mixing" collapse where the student wedges between modes.

## Why it matters

- Collapses two training stages into one, which is the dominant maintenance cost of production diffusion-distillation pipelines (each stage needs its own hyperparameters, checkpoints, and divergence failure modes).
- Scales to 33B omnimodal models, where multi-stage pipelines are brittle because the adversarial stage is unstable at that scale.
- Doubles as a good trajectory initialiser for downstream autoregressive video world models, which has knock-on effects for streaming generative rendering.

## Gotchas & tricks

- The fake-score network must track the student closely; too stale and distribution matching stops pulling toward the target. The paper uses frequent updates of `s_phi`.
- `lambda` balances trajectory vs distribution supervision; too high and the student overfits to the fake score, too low and it stays near the teacher's path.
- On-policy state sampling has higher variance than teacher-state sampling at the start of training; a short teacher-state warm-up can stabilise early steps.
- Data-free distillation assumes the teacher is the ground truth; teacher biases (mode collapse, prompt sensitivity) are inherited.

## Sources

- Paper: *AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression* — Gu, Fang, Song et al., NVIDIA — arXiv 2612.05524.
