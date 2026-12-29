# Angle-Scheduled Muon (ASM)

*Depth — makes Muon's silently-shrinking angular step size an explicit, schedulable hyperparameter.*

**TL;DR:** [Muon](muon.md) orthogonalizes momentum so every update has fixed Frobenius norm. But as training progresses the *weight* norm grows while update norm stays constant, so the **angular step** $\|\Delta W\|/\|W\|$ silently shrinks — Muon has an implicit, unintended decay schedule. ASM rescales each update to a prescribed fraction of the current weight norm, giving the practitioner an explicit angular schedule alongside the usual LR schedule.

**Prereqs:** [muon](muon.md), [_lr-schedules](_lr-schedules.md)
**Related:** [wsd-schedule](wsd-schedule.md), [_training-stability](_training-stability.md)

---

## What it is

Muon's step direction $\hat{M} = \mathrm{orth}(M)$ has $\|\hat{M}\|_F$ determined by shape alone, so $\|\Delta W\|_F = \eta \cdot \|\hat{M}\|_F$ is constant for a fixed LR. The weight norm $\|W\|_F$, however, grows over training. The ratio $r_t = \|\Delta W_t\|_F / \|W_t\|_F$ — the fraction of weight magnitude replaced per step — therefore *monotonically decreases*.

ASM reverses the causality: set a target angular step $r_t$ (your "schedule"), then **choose** the per-step length so $\|\Delta W_t\|_F = r_t \cdot \|W_t\|_F$. Direction is still Muon's orthogonalized momentum; only the step length is rescaled.

## How it works

Pseudocode for one ASM step:

```
M_t      = mu * M_{t-1} + g_t
hat_M    = newton_schulz(M_t)                   # same as Muon
target   = r_schedule(step) * frobenius(W)      # desired step norm
delta    = (target / frobenius(hat_M)) * hat_M  # rescale length only
W       -= delta
```

Extra cost per step: two Frobenius norms (W and $\hat{M}$). No extra matmuls beyond vanilla Muon.

The angular schedule $r_t$ is set like an LR schedule: warmup, main body, decay. Typical values are in the $10^{-3}$–$10^{-4}$ range; larger $r_t$ is more aggressive. Because the target is relative to weight norm, the hyperparameter transfers more cleanly across model sizes than an absolute LR.

## Why it matters

- **Removes an invisible second schedule.** Vanilla Muon already has an implicit LR schedule shaped by weight growth. ASM makes this explicit so WSD/cosine-style angular schedules are actually what the network sees.
- **Direct knob for stability vs. progress.** $r_t$ cleanly trades off exploration (large) and settling (small); Muon's fixed-norm step leaves no analogous knob.
- **Scale-invariant tuning.** Angular steps transfer across widths better than absolute LRs, because weight norms scale with shape.
- **Compositional.** ASM stacks on top of WSD-style stage splits (stable angular step, then angular decay) and plays well with weight decay as an orthogonal constraint.

## Gotchas & tricks

- **Watch for degenerate $\|W\|_F$ early.** At initialization, weight norms are small and target steps can be larger than one might expect. A short warmup on $r_t$ avoids the first-step blow-up.
- **Combining with weight decay.** Weight decay still shrinks $\|W\|_F$; ASM will compensate by taking proportionally smaller absolute steps. Tune WD and $r_t$ together.
- **Per-layer vs. global $r_t$.** A single global schedule usually works; a per-layer schedule can help in extremely wide/narrow models.
- **Benchmark against LR-only rescaling.** A fair baseline rescales Muon's LR to mimic the same angular trajectory. ASM's claimed gains are over LR rescaling, not just over fixed Muon.

## Sources

- Paper: *Angle-Scheduled Muon: Replacing Implicit Step Decay with an Explicit Schedule* — Huang, Zhang, Dai, Liu, Chu, Koniusz, 2026 — [arXiv:2612.34357](https://arxiv.org/abs/2612.34357).
- Prior: Muon optimizer — Jordan, 2024 — https://kellerjordan.github.io/posts/muon/
