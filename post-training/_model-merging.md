# Model Merging

*Taxonomy — combine several fine-tuned models into one without further training.*

**TL;DR:** Given several models $\{\theta_i\}$ fine-tuned from the same parent $\theta_0$, produce a single merged model $\theta^*$ by a closed-form combination of the deltas $\Delta_i = \theta_i - \theta_0$. No gradient steps. The variants differ on **what granularity to merge at** (scalar per model, per direction, per parameter), **how to resolve disagreements** across ingredients, and **whether hyperparameters are tuned or self-calibrated**.

**Related taxonomies:** [_post-training](_post-training.md), [../pre-training/_training-stability](../pre-training/_training-stability.md)
**Depth files covered here:** [../pre-training/model-souping](../pre-training/model-souping.md) · [calibflow](calibflow.md)

---

## The problem

Fine-tuning produces many useful specialists: a math-tuned checkpoint, a code-tuned checkpoint, an instruction-tuned checkpoint. Shipping one unified model that inherits their strengths is cheaper than training a joint multi-task model from scratch, and avoids maintenance cost of serving many.

What goes wrong if you naively linearly average them:

- **Destructive interference.** Deltas point in conflicting directions; averaging cancels them.
- **Magnitude imbalance.** One ingredient's delta dominates by norm; merging looks like keeping only it.
- **Shared-parent assumption violation.** If ingredients weren't fine-tuned from the same base, linear combinations drift into high-loss regions.

Every merging variant is a different fix to these.

---

## The shared pattern

```
θ_0 (parent)
Δ_i = θ_i - θ_0     (per-ingredient deltas)

θ*  = θ_0 + f(Δ_1, ..., Δ_N)        where f is a closed-form combiner
```

Every variant has:
- A **parent model** all ingredients share.
- **Deltas** $\Delta_i$ as the merging unit.
- A **combiner** $f$ — scalar weighted sum, per-direction mixture, sparsified sum, etc.
- No gradient step on the merged model (that would be fine-tuning).

---

## Variants

| Technique | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| [**Linear averaging / souping**](../pre-training/model-souping.md) (Wortsman 2022) | $\theta^* = \theta_0 + \frac{1}{N} \sum_i \Delta_i$ | Destructive interference between conflicting deltas | Multiple runs of the *same* recipe (seed / data-order variants) — the linear-mode-connectivity regime. |
| **Task arithmetic** (Ilharco 2023) — *no depth file yet* | $\theta^* = \theta_0 + \sum_i w_i \Delta_i$ with hand-tuned $w_i$ | Needs held-out set to tune $w_i$; "training-free" only in spirit | Combining task-specialist fine-tunes with human-assigned priorities. |
| **TIES-Merging** (Yadav 2023) — *no depth file yet* | Sparsify each $\Delta_i$ (top-k), then sign-vote per parameter, then sum | Top-k threshold is a free hyperparameter | Many ingredients with sparse, localized specializations. |
| **DARE** (Yu 2023) — *no depth file yet* | Randomly drop + rescale $\Delta_i$ entries, then sum | Introduces variance; needs rescaling calibration | Quick quality bump on top of task arithmetic. |
| [**CalibFlow**](calibflow.md) (Hong 2026) | Per-SVD-direction mixing with weights self-calibrated from the deltas' spectrum | SVD cost per layer; shared-parent still required | Training-free merging without a held-out tuning set. |
| **DESA** (2026) — *no depth file yet* | Delivered-energy spectral allocation for merging *RL-tuned* experts | RL-specific; may not generalize to SFT ingredients | Merging a set of RL-specialist experts from the same base. |

---

## How to choose

**Default for merging multiple runs of the same recipe** (seed / data-order variants, like OLMo-2 Stage 2): [souping](../pre-training/model-souping.md), uniform or greedy. Quality-stabilizing, nearly free.

**Default for merging a small number of task-specialists** (math + code + chat): task arithmetic with $w_i$ tuned on a mixed held-out set, or TIES if the specialists have narrow, sparse updates.

**When you have no held-out set** (e.g., merging community fine-tunes without a benchmark pool): [CalibFlow](calibflow.md) — self-calibrated.

**When ingredients fight each other in the same parameter directions**: TIES or DARE to resolve or randomize the sign conflicts before summing.

**When ingredients are RL-specialists** (post-RLVR): DESA's spectral allocation is tuned for that regime.

---

## Adjacent but distinct

- **LoRA / adapter composition** — merge low-rank *adapters*, not full fine-tunes. The low-rank factorization makes some mergers (TIES, task-arithmetic) trivial but makes others (CalibFlow's spectral) collapse to task-arithmetic.
- **Soup + fine-tune** — soup for initialization, then one more round of fine-tuning. Breaks the "training-free" property but often outperforms pure soup. Not in this taxonomy.
- **Distillation of a merged teacher** — if you want a *different-size* output model, distill rather than merge. Not training-free.
- **Expert routing (MoE)** — keeps ingredients separate and routes per-token. Not merging.

---

## Sources

- Paper: *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time* — Wortsman et al., 2022.
- Paper: *Editing Models with Task Arithmetic* — Ilharco et al., 2023.
- Paper: *TIES-Merging* — Yadav et al., 2023.
- Paper: *DARE: Drop And REscale* — Yu et al., 2023.
- Paper: *CalibFlow: Self-Calibrated Spectral Flow for Training-Free Model Merging* — Hong et al., 2026 — [arXiv 2612.38977](https://arxiv.org/abs/2612.38977).
- Paper: *DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts* — 2026 — [arXiv 2612.39741](https://arxiv.org/abs/2612.39741).
