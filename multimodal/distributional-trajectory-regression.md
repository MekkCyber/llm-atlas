# Distributional Trajectory Regression (DTR)
*Depth — a single-stage diffusion-distillation loss that pins trajectory and distribution supervision to the same student state.*

**TL;DR:** DTR is a joint distillation objective for few-step diffusion models. Prior joint methods applied trajectory supervision (match teacher velocity) and distribution supervision (match teacher samples) to *different* student states, which lets the student drift distributionally and collapses diversity. DTR continuously parameterises the student's output trajectory inside each large transition and lands *both* losses on the same on-policy intermediate state. Combined with a parameterised fake-score estimator that kills distribution mixing, DTR yields SOTA data-free distillation across text-to-image, text-to-video, and omnimodal diffusion from 5.6B to 33B.

**Prereqs:** [../post-training/_post-training.md](../post-training/_post-training.md)
**Related:** [../post-training/dpo.md](../post-training/dpo.md), [../architectures/_normalization.md](../architectures/_normalization.md)

---

## What it is

A distillation loss for teacher→student few-step diffusion. "Trajectory supervision" means the student should move through sample space along the teacher's velocity field; "distribution supervision" means the student's induced output distribution at a timestep should match the teacher's. Both are standard, but prior work applied them at *different* student states — e.g. trajectory at an off-policy teacher state, distribution at the student's sample — which makes the two losses incoherent and lets diversity drift.

## How it works

Within each large transition $t_i \to t_{i+1}$ the student maps noise to a chain of intermediate states $x^{(i)}_{s}$ for $s \in [t_i, t_{i+1}]$ (continuously parameterised). DTR:

1. Rolls the student forward along its *own* trajectory — on-policy states only.
2. At each sampled intermediate $x^{(i)}_s$, evaluates **both**:
   - trajectory loss = $\lVert v_\theta(x^{(i)}_s, s) - v_{\text{teacher}}(x^{(i)}_s, s) \rVert$ (velocity match), and
   - distribution loss computed against a parameterised fake score (rather than a plain classifier) to avoid distribution mixing.
3. The two losses share the same state, so narrowing the student↔teacher state gap directly tightens teacher velocity feedback.

Training is single-stage: no separate pre-train/post-train split, no data pipeline (the paper is data-free).

## Why it matters

Few-step distillation of frontier-size video diffusion was previously quality-fragile at scale. DTR demonstrates clean data-free distillation up to 33B and, when carried into autoregressive video diffusion post-training, improves trajectory initialisation for video world models and streaming generative rendering. Real-time video generation (world models, streaming agents) depends on this kind of distillation working at frontier scale.

## Gotchas & tricks

- The "same intermediate state" discipline is load-bearing: off-policy trajectory supervision on student states defeats the point.
- A naive fake-score estimator leaks distribution mixing and is worse than trajectory-only; the parameterised fake score is required for the distribution loss to be actually useful.
- DTR is a *single-stage* recipe — don't layer the usual two-stage distillation on top; the paper's wins come from the shared-state coupling.

## Sources

- Paper: *AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression* — Gu et al., 2026 — [arXiv:2612.05524](https://arxiv.org/abs/2612.05524)
- Project page: https://nvlabs.github.io/AnyFlow/2.0/
