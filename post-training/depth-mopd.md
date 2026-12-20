# Depth-MOPD
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Multi-teacher on-policy distillation that supervises *intermediate layers*, not just logits. Depth-MOPD measures where each RL specialist most diverges from the shared base — typically middle layers — and fuses teachers at those depths weighted by directional alignment with the student. An online layer-selection rule concentrates loss on the highest-divergence layers at each step.

**Prereqs:** [grpo.md](./grpo.md), [_rl.md](./_rl.md), [../pre-training/model-souping.md](../pre-training/model-souping.md)
**Related:** [rejection-sampling.md](./rejection-sampling.md)

---

## What it is

After RL specialization, teams end up with several specialist checkpoints (math, code, instruction-following, agentic). To ship one model they either **soup** weights (fast, often lossy on hard capabilities) or **distill** on specialists' outputs (slower, better). Standard multi-teacher on-policy distillation (MOPD) supervises only the final-layer logits, which leaves most of the specialists' adaptation unused: internal measurements show that specialists' deltas from the base are concentrated in middle layers, not the output head.

## How it works

Three moves:

1. **Depth-wise supervision.** For each student layer $\ell$, build a fused teacher representation
   $$ h^{\mathrm{teacher}}_{\ell} = \sum_k w_{k,\ell}\,h^{(k)}_{\ell}, $$
   where $w_{k,\ell}$ is the per-layer, per-teacher weight.
2. **Alignment-weighted fusion.** Compute $w_{k,\ell}$ from the cosine alignment between teacher $k$'s update direction at layer $\ell$ and the student's current gradient direction at that layer. Specialists whose update direction points where the student wants to go get higher weight.
3. **Online layer selection.** At each step, rank the student's layers by current loss magnitude and supervise only the top-$m$. This cuts full-depth compute without losing recovery.

The objective is standard on-policy KD (student-generated rollouts, teacher-conditioned KL on activations + logits) plus the depth-wise loss.

## Why it matters

- **Closes the specialization gap.** Recovers ~90% of the base→specialist gap across math, coding, and instruction-following at three scales on two model families.
- **Beats output-only MOPD by 8.2–14.5 points** in overall recovery. The average coding score exceeds the coding specialist's at every scale — merging adds something.
- **Cheaper than full-depth KD.** Online layer selection matches full-depth supervision while using **39.7% less** training compute.

## Gotchas & tricks

- **Layer alignment requires same-arch teachers.** Specialists must share the base architecture for layer indices to correspond; cross-arch distillation needs a projection head.
- **Alignment weights drift.** Recompute cosine alignment every N steps; stale weights over-anchor to the first-seen teacher.
- **Layer-selection top-$m$ is sensitive.** Too small leaves recovery on the table; too large erases the compute win. Paper's default ~30% of layers per step.
- **Soup first, distill second?** Not studied here — but Depth-MOPD starts from the base, not a soup, so weight-merging is orthogonal.

## Sources

- Paper: *A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth* — Liu, Cheng, Yu, Li, Li (HK PolyU / SCU / SJTU / Huawei, 2026) — [arXiv:2612.28238](https://arxiv.org/abs/2612.28238).
