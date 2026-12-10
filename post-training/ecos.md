# ECOS: Exploration-Calibrated On-Policy Self-Distillation

*Depth — an on-policy self-distillation stabilizer that filters reward-extrapolated targets by their effect on student entropy.*

**TL;DR:** Reward extrapolation sharpens on-policy self-distillation targets by amplifying teacher–student log-probability gaps, but can send the student into entropy collapse — nearly deterministic sampling, degenerate outputs — within a few training steps. ECOS estimates each extrapolated target's effect on the student's generation entropy, keeps targets whose entropy reduction matches the teacher's, and recalibrates those that would collapse exploration.

**Prereqs:** [_on-policy-distillation.md](_on-policy-distillation.md), [grpo.md](grpo.md)
**Related:** [ophd.md](ophd.md), [teacher-manifold-reachability.md](teacher-manifold-reachability.md), [rejection-sampling.md](rejection-sampling.md)

---

## What it is

On-policy self-distillation (OPSD) runs the student on its own trajectories and scores each token against a teacher's distribution. Standard OPSD under-uses the teacher — raw targets are close to the student's own logits, so the gradient is small. **Reward extrapolation** amplifies the gap: for each token, construct a target that further widens the teacher–student log-prob difference.

Extrapolated targets are empirically unstable. The paper reports runs that collapse within a handful of steps: the student's generation entropy drops abruptly, sampling becomes nearly deterministic, outputs degenerate into short repetitive strings. ECOS is the stabilizer that keeps the extrapolation benefit without the collapse.

## How it works

For each token the student generates at position $t$:

1. Compute the extrapolated teacher target $p^{\text{ext}}_t$ by amplifying the raw teacher logits against the student's.
2. Estimate the **entropy delta** the extrapolated target would induce on the student's own generation:
   - $\Delta H_{\text{student}} = H(p^{\text{ext}}_t) - H(p_{\text{student},t})$
   - Compare to the teacher's own entropy change at the same state.
3. If $|\Delta H_{\text{student}}|$ is consistent with the teacher's, **keep** $p^{\text{ext}}_t$ as the target.
4. If it would reduce entropy more aggressively than the teacher's, **recalibrate** by interpolating back toward the raw teacher target until the entropy delta matches.

Operationally: a per-token scalar `ecos_scale[t]` dampens the extrapolation. The rest of the OPSD loss (KL or cross-entropy against $p^{\text{ext}}_t$) is unchanged, so ECOS is drop-in.

## Why it matters

- **Unlocks aggressive extrapolation at scale.** The fastest-learning OPSD regime was previously the least stable; ECOS makes it the default.
- **Cross-seed stability.** Under ECOS, failed-run frequency across random seeds drops to near-zero in the paper's 15 task × scale grid, where plain OPSD had seed-dependent collapse.
- **Signal, not clipping.** Unlike entropy regularization (which penalizes low entropy uniformly), ECOS acts only on targets that *cause* collapse, preserving sharpening when it's safe.
- **Framework-agnostic.** The entropy-delta filter attaches to any teacher distribution — same-architecture, larger, or mixed.

## Gotchas & tricks

- **Entropy is estimated from the student's logits**, not sampled rollouts — otherwise the per-token filter is too noisy to use.
- **Interpolation target matters.** The paper recalibrates toward the raw (un-extrapolated) teacher target; falling back to the student's own distribution is weaker and still collapses in some seeds.
- **Doesn't fix out-of-family teachers.** Collapse from reward extrapolation is a different failure from distributional unreachability — for that, see [teacher-manifold-reachability.md](teacher-manifold-reachability.md).
- **Signature failure.** If a run with vanilla OPSD shows entropy plummeting and outputs shortening, that's the exact failure ECOS is designed to prevent.
- **Throughput cost is small** — one extra per-token entropy computation; the backward pass is unchanged.

## Sources

- Paper: *ECOS: Exploration-Calibrated On-Policy Self-Distillation* — Zhang, Dai, Liu, Chu, Koniusz (Amap / Alibaba, UNSW, CSIRO) — 2026 — [arXiv:2612.09310](https://arxiv.org/abs/2612.09310).
