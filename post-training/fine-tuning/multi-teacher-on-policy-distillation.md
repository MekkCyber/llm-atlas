# Multi-Teacher On-Policy Distillation (Depth-MOPD)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Distill several RL specialists (one per task family — math, code, instruction-following) into a single student by aligning **intermediate-layer** predictions, not just output tokens, and *dynamically* selecting the layers to supervise based on which are currently farthest from the teacher. On-policy: student samples its own rollouts and is scored against teacher predictions on the student's trajectories. Introduced by Depth-MOPD (2026).

**Prereqs:** [../rejection-sampling.md](../rejection-sampling.md), [../_post-training.md](../_post-training.md)
**Related:** [../grpo.md](../grpo.md), [../rlvr.md](../rlvr.md), [../../pre-training/model-souping.md](../../pre-training/model-souping.md)

---

## What it is

The "many specialists → one deployable model" problem comes up every post-training cycle: you've run separate RL on math, code, and instruction-following, and you don't want to serve three models. Options:

- **Output-only distillation** on the teachers' logits: loses the teacher's intermediate structure.
- **Weight merging / souping** ([model-souping](../../pre-training/model-souping.md)): fast but destructive when specialists diverged much from the base.
- **Multi-teacher on-policy distillation:** align intermediate hidden states, dynamically per step.

Depth-MOPD takes the third route and adds a dynamic layer-selection mechanism.

## How it works

For each training step, with student $S$ and specialist teachers $\{T_1, \ldots, T_K\}$ (one per capability):

1. **On-policy rollout.** Student generates a response $o$ from a task prompt $q$ sampled with capability label $k$. Only teacher $T_k$ (the matching specialist) will supervise this trajectory.
2. **Per-layer loss computation.** For each transformer layer $\ell$, compute the distillation loss between $S$'s hidden state $h^\ell_S$ and $T_k$'s $h^\ell_{T_k}$ on the student's own tokens:
   $$
   L_\ell = \mathrm{KL}\big(\,\text{project}(h^\ell_S)\,\|\,\text{project}(h^\ell_{T_k})\,\big) \quad \text{(per token, averaged)}
   $$
3. **Dynamic layer selection.** Keep the top-$m$ layers by loss (the "highest-loss" layers — where the student is currently weakest). Backprop only through those. $m$ is small; the paper uses $m = 2$–$4$ out of all layers.
4. **Output-token loss as a floor.** Standard output-KL is also included with a small weight, so the student is anchored to the teacher's distribution.

The capability routing (which teacher supervises which rollout) is by dataset tag — no learned router.

## Why it matters

Output-only distillation can lose 30–50% of specialist quality. Depth-MOPD closes **~90% of the base→specialist gap** across three capability families and two model families at three scales, *with less training compute* than the output-only baseline (fewer layers backpropped per step). This changes the economics of the specialist-fusion step: you can run many narrow RL specialists and fuse them cheaply.

Also reframes distillation: the question isn't "which layer is most important" (fixed) but "which layer is currently farthest from the teacher" (dynamic per step).

## Gotchas & tricks

- **Projection head choice.** Teachers and student can have different hidden dimensions; a shared linear projection per layer-pair is the simplest design.
- **The dynamic selection hyperparameter $m$ matters more than the layer indices.** $m$ too high ⇒ cost jumps; too low ⇒ the signal isn't dense enough to close the gap.
- **Teacher drift.** If specialists diverged significantly from a common base, the mid-layer representations may not be aligned enough for KL on projected states to be meaningful. Depth-MOPD assumes specialists share lineage.
- **On-policy is the expensive part.** If you can afford only off-policy distillation (student doesn't generate during distillation), the depth-dynamic layer selection still helps, but less.
- **Not a full replacement for RL.** The ceiling is the specialist teacher's capability; this is a consolidation step, not a performance-gain step.

## Sources

- Paper: *A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth* — Liu, Cheng, Yu, Li, Li, HK PolyU / Huawei, 2026 — [arXiv:2612.28238](https://arxiv.org/abs/2612.28238).
