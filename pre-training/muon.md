# Muon — matrix-level orthogonalized momentum optimizer

*Depth — a per-matrix optimizer that approximately orthogonalizes each parameter's momentum before each update, as an alternative to AdamW's element-wise rule.*

**TL;DR:** AdamW treats every parameter scalar independently (element-wise first- and second-moment estimates). **Muon** treats every weight **matrix** as the unit of update: maintain a momentum matrix, then **approximately orthogonalize it** with Newton–Schulz iterations before taking a step. Reported to match AdamW quality at ~half the compute-optimal FLOPs. Validated at frontier MoE scale by **AliceAI-Foundation-80B-A3B-Base** (2026), which also contributes a distributed implementation: split MoE tensors along the expert axis, assign matrices to owner GPUs via longest-processing-time scheduling, pipeline comm with compute — roughly halves optimizer-step time.

**Prereqs:** [_training-stability](_training-stability.md), [_lr-schedules](_lr-schedules.md)
**Related:** [fp8-training](fp8-training.md), [../case-studies/aliceai-foundation](../case-studies/aliceai-foundation.md)

---

## What it is

A **matrix-level** optimizer. For each weight matrix $W \in \mathbb{R}^{m \times n}$:

```
M_t = μ * M_{t-1} + G_t              # momentum on the gradient matrix
U_t = NewtonSchulz(M_t)              # approximate orthogonalization
W_t = W_{t-1} - η * U_t              # standard LR step
```

Compared to AdamW's $\mathrm{Adam}(g_i) = m_i / (\sqrt{v_i} + \epsilon)$ per-scalar update, Muon operates on the full matrix: the update direction is the orthogonalized momentum, not the element-wise normalized gradient. The Newton–Schulz iteration approximates the orthogonal polar factor of $M_t$ without an SVD.

The motivating intuition: per-scalar normalization under-uses the fact that neural-network weight matrices have *coordinated* structure. Orthogonalizing the update preserves rank and prevents any single singular direction from dominating the step — a kind of adaptive step-size that respects matrix geometry.

## How it works

### Per-step update (single-GPU view)

```
for each weight matrix W in trainable matrices:
    G = grad(W)
    M = μ * M + G                    # momentum state (one matrix per W)
    U = newton_schulz(M, k_iters)    # typically 3–5 iters
    W = W - η * U
```

Newton–Schulz orthogonalization of a matrix $A$ runs a few iterations of $A \leftarrow \tfrac{3}{2} A - \tfrac{1}{2} A A^\top A$ (or variants), driving $A$ toward its polar factor. Three to five iterations suffice in practice.

Non-matrix parameters (biases, scalars, LN gains) are typically updated with AdamW as a fallback — Muon only "owns" the 2D parameter tensors.

### Why fewer iterations are enough

Momentum already smooths the gradient over time. Only a coarse orthogonalization is needed — perfect orthogonality is not the goal, uniform conditioning across singular values is.

### Distributed implementation (AliceAI-Foundation, 2026)

Scaling Muon to a frontier-size MoE adds systems problems: each matrix must be orthogonalized, and MoE weight matrices are expert-sharded.

- **Expert-axis tensor splitting.** MoE expert matrices are shardable along the expert axis — orthogonalize each expert's matrix independently; no cross-expert all-reduce needed for the Newton–Schulz step.
- **Owner-GPU scheduling (longest-processing-time).** Assign each matrix to a specific GPU as its "owner" — larger matrices get assigned first, balancing the per-step orthogonalization workload across GPUs.
- **Communication / compute pipelining.** While one matrix is being orthogonalized on its owner, the next matrix's momentum is being all-reduced from workers to its owner. Overlap.

Result: ~2× faster optimizer step vs a naive distributed Muon that orthogonalizes serially.

## Why it matters

- **~2× compute-optimal efficiency vs AdamW** reported in prior work and validated at MoE frontier scale in AliceAI-Foundation.
- **No extra learnable state beyond momentum.** AdamW holds two (first and second moment); Muon holds one.
- **Matrix geometry is used, not averaged out.** For transformer blocks, where weights are inherently matrix-shaped, the matrix-level optimizer aligns with the problem structure.
- **Validated at 80B MoE scale** by AliceAI-Foundation's full pretraining run — moves Muon from "interesting at 1–3B" to "deployable at frontier."

## Gotchas & tricks

- **Newton–Schulz iteration count is a hyperparameter.** Too few (1–2) and orthogonalization is poor; too many (>5) adds compute without quality. 3–5 is the sweet spot.
- **Not for every parameter.** Scalars, biases, embedding tables and LN gains are better left to AdamW — orthogonalization doesn't apply.
- **LR schedule differs from AdamW.** Because the update's magnitude is bounded (orthogonal matrix has unit singular values), LR plays a different role. Prior Muon runs use larger LR; AliceAI reports 8.2e-4 under a linear schedule for the general pretraining stage at 2048 hidden dim, 33M-token batch.
- **FP8 interaction is non-trivial.** Orthogonalization is sensitive to low precision; keep Newton–Schulz iterations in BF16 or FP32 even inside an otherwise FP8 training stack.
- **Distributed comm cost matters.** Without the AliceAI-style ownership scheduling, the all-reduce + per-GPU orthogonalization overhead erodes the FLOPs win. Treat the optimizer as a systems problem, not a drop-in.
- **Combine with standard warmup.** Despite the bounded update, warmup still helps — Muon is not immune to early-training instability.

## Sources

- Paper: *Muon: An Optimizer for Hidden Layers in Neural Networks* — Jordan et al., 2024 — the source algorithm, prior comparisons with AdamW.
- Paper: *AliceAI-Foundation-80B-A3B-Base* — Yandex, 2026 — arXiv:2611.34529 — first large-MoE validation and the distributed implementation (expert-axis split, LPT owner scheduling, comm/compute pipelining).
