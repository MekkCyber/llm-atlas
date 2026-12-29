# Muon

*Depth — a matrix optimizer that orthogonalizes momentum to put every weight update on the same scale.*

**TL;DR:** Muon is a drop-in replacement for AdamW on 2D (matrix-shaped) parameters. Instead of Adam's per-coordinate adaptive step, it orthogonalizes the momentum matrix via a Newton–Schulz iteration before applying it, so every update has a Frobenius norm set deterministically by learning rate and matrix shape. The effect is a well-behaved, **scale-equalized** step across layers — frontier labs are increasingly using Muon on linear/attention weights and keeping AdamW only on embeddings and biases.

**Prereqs:** [attention](../fundamentals/attention.md), [_lr-schedules](_lr-schedules.md)
**Related:** [angle-scheduled-muon](angle-scheduled-muon.md), [_training-stability](_training-stability.md), [fp8-training](fp8-training.md)

---

## What it is

For a 2D parameter $W \in \mathbb{R}^{m \times n}$ with momentum $M$, AdamW applies an elementwise adaptive step. Muon instead treats $M$ as a matrix and applies its **orthogonal projection** $\mathrm{orth}(M) = U V^\top$ (where $M = U \Sigma V^\top$ is the SVD) as the update direction. The learning rate scales the orthogonalized update, not raw momentum.

Muon only replaces AdamW on 2D linear-layer weights. Embeddings, LayerNorm scales, biases, and the final head are kept on AdamW because they are 1D or require per-coordinate adaptation.

## How it works

1. Accumulate momentum: $M_t = \mu M_{t-1} + g_t$ with gradient $g_t$ and momentum coefficient $\mu$ (e.g. 0.95).
2. Orthogonalize: approximate $\mathrm{orth}(M_t)$ via 5–7 steps of **Newton–Schulz** iteration — a short polynomial of matrix multiplies, no SVD needed. The polynomial is tuned so its spectrum maps singular values toward 1.
3. Update: $W_t = W_{t-1} - \eta \cdot \mathrm{orth}(M_t)$, scaled by a shape factor $\sqrt{\max(m,n)}$ to keep per-coordinate magnitude comparable across layer sizes.

Because $\|\mathrm{orth}(M_t)\|_F^2 = \min(m,n)$, every update has a **fixed Frobenius norm** that depends only on $\eta$ and the matrix shape — not on the current gradient magnitude. This is the key distinction from AdamW.

## Why it matters

- **Scale equalization across layers.** Early vs. late layers, large vs. small matrices all take similar-magnitude steps. This removes a whole class of tuning headaches, especially at scale.
- **Faster convergence per FLOP.** Reported ~1.5–2× speedups over AdamW on small-to-mid LLM pretraining at matched hyperparameters.
- **Fewer hyperparameters that matter.** Weight decay and LR warmup still matter; most everything else (Adam β2, eps) goes away for the matrix params.
- **Composes with FP8 training.** Orthogonalization is numerically well-behaved and the deterministic step norm plays well with low-precision accumulators.

## Gotchas & tricks

- **Don't apply to embeddings or heads.** Elementwise adaptation is still better there; keep AdamW on those parameters.
- **Newton–Schulz polynomial choice matters.** Standard "quintic" iteration is the modern default; cheaper polynomials diverge for extreme singular values.
- **LR units are different from AdamW.** Effective step is $\eta \cdot \sqrt{\max(m,n)}$ Frobenius norm — LRs don't transfer; retune.
- **Weight norm grows unopposed.** Since update norm is fixed while weight norm grows, the *angular* step silently shrinks across training — see [angle-scheduled-muon](angle-scheduled-muon.md) for an explicit fix.
- **Communication cost.** The Newton–Schulz iterates require matrix-matrix products; under tensor parallelism this adds a few collective ops per step. Overhead is small but not zero.

## Sources

- Blog/Code: *Muon: An optimizer for hidden layers in neural networks* — Keller Jordan, 2024 — https://kellerjordan.github.io/posts/muon/
- Paper: *Muon is Scalable for LLM Training* — Moonshot AI, 2025 — scaling study and recipes used in Kimi models.
- Paper: *Angle-Scheduled Muon: Replacing Implicit Step Decay with an Explicit Schedule* — Huang et al., 2026 — [arXiv:2612.34357](https://arxiv.org/abs/2612.34357).
