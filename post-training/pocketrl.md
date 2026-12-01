# PocketRL

*Depth — memory-efficient RLVR that trains a 7B on one RTX 5090 and a 27B on four, via activation-basis gradient projection and a 16-bit weight remainder trick.*

**TL;DR:** A memory-efficient codebase for [RLVR](rlvr.md). Two orthogonal moves: **ActGRA** projects per-layer gradients and optimizer state onto a basis fitted to the layer's **input activations** via QR factorization, retaining more signal than random projection at the same budget. A **fp16 weights + small per-weight remainder** scheme preserves small updates that fp16 would otherwise round away *and* reuses the fp16 weights for inference. Together: **84% training-memory cut** on a 7B; comparable accuracy to released 7B RL models at **<9% of their training cost**; no CPU offloading.

**Prereqs:** [rlvr](rlvr.md), [../pre-training/fp8-training](../pre-training/fp8-training.md)
**Related:** [grpo](grpo.md), [../quantization/_number-formats](../quantization/_number-formats.md)

---

## What it is

An RLVR training stack built around two memory-saving algorithms that compose: one for *gradient + optimizer state*, one for *weights*. The system claim is 7B on a single consumer GPU (RTX 5090) and 27B on four — no offloading, no DRAM/NVMe swap, no dense fp32 replica.

## How it works

### ActGRA — activation-basis gradient projection

Background: GaLore and similar methods project each layer's gradient $G \in \mathbb{R}^{m \times n}$ onto a low-rank subspace to compress optimizer state. The usual projection matrix is **data-independent** (random or SVD-of-gradient). Random projections lose signal; SVD-of-gradient needs an expensive extra factorization.

ActGRA's choice: **use the layer's own input activations** as the subspace's basis. Collect activations across a batch, run QR factorization to extract an orthonormal basis $Q$, and project the gradient as $\tilde{G} = Q^\top G$. Store and update $\tilde{G}$ (and the optimizer state) in the compressed space; reconstruct the full gradient when needed by $G \approx Q \tilde{G}$.

```
Q, _ = qr(activations)     # activations: [batch*seq, d_in]
G_tilde = Q.T @ G          # [rank, n] instead of [m, n]
# optimizer state lives in rank-sized tensors
```

The intuition: the rows of $G$ that matter are the ones aligned with the layer's actual activations (a quiet feature direction gets a quiet gradient component). An activation-derived basis retains the high-utility directions better than a random one.

### Weight remainder — fp16 weights + small per-weight correction

Standard mixed-precision training keeps a fp32 master copy of the weights. The master is what the optimizer updates; a fp16 copy is used for forward/backward. This doubles weight memory.

PocketRL's alternative: store weights in **fp16** (single copy) with a **small per-weight remainder** $r$ (a few bits) that captures the fraction fp16 would have rounded away. The optimizer update lands in fp16 + r; on overflow into the next fp16 bit, the remainder is reset and fp16 ticks. Forward/backward uses the fp16 weights directly — no inference-time reconstruction.

```
w_eff = w_fp16 + r * eps             # eps = small ulp-level step
# optimizer: update(w_eff), then re-quantize to (w_fp16, r)
```

Effectively this is a form of residual quantization applied to the master weights: fp16 gives you the magnitude, $r$ gives you the sub-ulp precision needed so small RL updates don't vanish. Memory is ~1.1× fp16, not 3× (fp16 + fp32).

### System numbers

- 7B RLVR on one **RTX 5090**, 27B on four — no CPU offload.
- **84%** training-memory cut for 7B vs. a fp16+fp32 baseline.
- Accuracy comparable to released 7B RL models at **<9%** of their training cost.
- Code released.

## Why it matters

- **Single-GPU 7B RL becomes real.** Prior open RL recipes assumed clusters; PocketRL puts the frontier of hobbyist-scale RL on a consumer card.
- **Both tricks are drop-in.** ActGRA replaces a projection matrix in any GaLore-style framework; the weight-remainder trick slots in wherever a fp32 master lives.
- **The activation-basis insight generalizes.** The idea that gradient compression should be data-aware (basis fitted to activations) is a reusable primitive far beyond RLVR.
- **Changes the open-RL cost model.** <9% of released-model training cost at comparable accuracy is a big shift for the budget of open post-training work.

## Gotchas & tricks

- **ActGRA rank is a hyperparameter.** Too low and gradients lose accuracy; too high and the memory win shrinks. The paper reports a per-layer rank schedule.
- **QR factorization of activations has to be cheap.** Batch and sequence dimensions can blow up; the paper down-samples before QR.
- **Weight-remainder bits ≠ training precision.** Only a few bits of remainder are kept; this is enough for RL fine-tuning deltas but would *not* be enough for pretraining from scratch at scale.
- **Mixed with inference kernels.** Because the fp16 weights are reused for inference, serving code that assumes a separate fp32 master has nothing to adapt; this is a feature, not a cost.
- **Not for every optimizer.** AdamW-like optimizers with momentum and variance states gain the most (two large tensors per layer to compress). Optimizers with smaller state (Lion, Shampoo variants) gain proportionally less.
- **Measure memory where you spend it.** Activations still dominate training memory at long contexts; ActGRA + remainder primarily cut *optimizer and weight* memory. Pair with gradient checkpointing if context is the ceiling.

## Sources

- Paper: *Training a 7B Language Model with Reinforcement Learning on One RTX 5090* — PocketRL, 2026 — arXiv:2611.37942. Introduces ActGRA, the weight-remainder trick, the single-GPU training numbers, and the open codebase.
