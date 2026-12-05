# Distributional Trajectory Regression (DTR)

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A single-stage **diffusion distillation** loss that unifies **trajectory regression** (preserve teacher dynamics) with **distribution matching** (correct student-teacher divergence). Both supervisions are applied to the **same on-policy student states** along a continuously parameterized trajectory, and a **parameterized fake score** prevents distribution mixing in standard fake-score estimation. Introduced as **AnyFlow 2.0**; reports state-of-the-art data-free few-step distillation across 5.6B–33B text-to-image, text-to-video, and omnimodal models.

**Prereqs:** [_rl](../_rl.md) (for the policy-gradient analogy), [fp8-training](../../pre-training/fp8-training.md)
**Related:** [dpo](../dpo.md), [ppo](../ppo.md)

---

## What it is

Few-step diffusion distillation turns an $N$-step teacher into a $K$-step student ($K \ll N$). Two dominant families of loss have existed separately:

- **Trajectory-based** (progressive distillation, AnyFlow v1). Match the student's intermediate states to the teacher's at matched noise levels. Preserves teacher dynamics; prone to **diversity loss**.
- **Distribution-matching** (DMD, SiD). Push the student's output distribution toward the teacher's via a learned fake score. Preserves diversity; prone to **drift away from teacher dynamics**.

DTR unifies them in a single loss, applied to the **same states**, at supervision points chosen from a **continuous trajectory parameterization** rather than fixed step counts.

## How it works

Let $T$ be the teacher denoiser and $S$ the student. For each training step:

1. **Sample a continuous trajectory parameter** $\tau \in [0, 1]$, not a discrete step index. This decouples supervision placement from the student's step count.
2. **Roll out the student** on-policy to the state $x_\tau$ at parameter $\tau$.
3. **Apply both losses at the same $x_\tau$:**
   - **Trajectory term:** $\|S(x_\tau, \tau) - T(x_\tau, \tau)\|^2$ — the student's prediction matches the teacher's at this state and parameter.
   - **Distributional term:** standard distribution-matching loss using a **parameterized fake score** $s_\phi(x_\tau, \tau)$. The fake score is conditioned on $\tau$, so it doesn't collapse to a distribution averaged over all noise levels.
4. **Direct-sum** the two losses with a schedule-dependent weight.

The parameterized fake score is the key fix: in prior DMD-style losses, the fake score is a single density estimator that mixes contributions from all noise levels along the student's trajectory, which smears the signal. Conditioning it on $\tau$ gives each supervision point its own target.

## Why it matters

- **Unifies two previously-conflicting families** into one stable loss. No two-stage schedule, no separate trajectory then distribution phases.
- **Data-free.** Training uses only teacher outputs on student-rolled states — no held-out dataset of final images or videos required. This is the mainline distillation setup in production.
- **Scales to 5.6B–33B.** The paper reports SOTA on text-to-image, text-to-video, and omnimodal models in this range. Bigger-teacher distillation is where diversity loss historically bites hardest, and DTR beats the field there.
- **Provides a stronger init for autoregressive video post-training.** Downstream work (like paper 14's Native Autoregressive Few-step Video Diffusion) can start from a DTR-distilled bidirectional teacher.

## Gotchas & tricks

- **Continuous $\tau$ vs. discrete step index.** During inference the student still runs at $K$ discrete steps; the continuous parameter is only for supervision placement during training. Don't conflate.
- **Fake score needs its own training loop.** The parameterized fake score $s_\phi$ is itself a learned network (typically small). It must be trained to equilibrium before (or in alternating fashion with) the student — otherwise the distributional term is noise.
- **Weight schedule between trajectory and distribution terms matters.** Early training: trajectory dominates. Late: distribution dominates. Fixed weights underperform scheduled ones in the paper's ablations.
- **Omni-modal models.** The paper reports DTR works across modalities (image, video, mixed) with the same loss form. In practice, the fake-score network may need per-modality heads.
- **Not for from-scratch training.** DTR is a distillation loss; it presumes a teacher. For training a generative model from scratch, standard flow-matching / diffusion objectives still apply.

## Sources

- Paper: *AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression* — Yuchao Gu et al. (NVIDIA), 2026 — [arXiv:2612.05524](https://arxiv.org/abs/2612.05524).
- Background: *Progressive Distillation for Fast Sampling of Diffusion Models* — Salimans & Ho, 2022 — trajectory precursor.
- Background: *Distribution Matching Distillation* (DMD) — Yin et al., 2024 — the distribution-matching family DTR unifies with.
