# Activation Sparsity
*Depth — dynamic top-$K$ over gated-MLP hidden units is equivalent to MoE routing, and can be exploited at inference for free sparsity.*

**TL;DR:** In a dense gated MLP, most hidden units have small gate magnitudes on most tokens. Keeping only the top-$K$ at inference time (or training with an enforced top-$K$) recovers an MoE-like compute profile without a routing module — because the gate *is* the router.

**Prereqs:** [gated-mlp](gated-mlp.md), [_moe](_moe.md)
**Related:** [transformer-block](transformer-block.md)

---

## What it is

Modern LLMs have gated MLP blocks with hidden width $m \approx 3 \text{–} 4 \cdot d$. On any given token, most of the $m$ gate scalars $g_i(x) = \sigma(u_i^\top x)$ are near zero. *Activation sparsity* is the observation that only the top-$K$ hidden units with $K \ll m$ account for almost all of the output, so the rest can be skipped at zero or near-zero quality cost.

Framed via the [gated-mlp](gated-mlp.md) equivalence, this is dynamic top-$K$ MoE routing with $m$ rank-1 experts and no router parameters — the router is the activation function itself.

## How it works

Three variants, in increasing invasiveness:

1. **Inference-time thresholding.** At each token, compute all $m$ gates, pick the top-$K$ (or the above-threshold set), and compute only those columns of $W_3$'s product. Needs no retraining. Works when the base activation already induces sparsity — ReLU, ReGLU, and thresholded SwiGLU give 40–90% hidden-unit sparsity on realistic inputs (Mirzadeh 2023 for ReLU; subsequent work extends to SwiGLU).

2. **Training-time sparsity regularizer.** Add an $\ell_1$ or top-$K$ penalty on the gate vector during training to push the distribution sparser without changing the forward pass. Produces a model whose natural activation is sparse at inference.

3. **Explicit top-$K$ routing at train and test.** Treat the gated MLP as an MoE layer with $m$ rank-1 experts, train with a hard top-$K$ gate (plus optional load-balancing loss). The fused matmul form is lost, but on specialized kernels this is a real throughput win.

Variant 1 is a drop-in inference optimization; variant 3 is an architecture decision.

## Why it matters

- **Free inference speedup.** On realistic prompts, a thresholded SwiGLU model can skip 60–80% of hidden-unit multiplies without quality loss, once kernels exist to exploit it. Particularly important for memory-bound decode on consumer GPUs (the FFN is often the bottleneck after attention).
- **Bridges dense and MoE deployment.** A single trained model can be served densely (quality default) or sparsely (latency default) without retraining.
- **Expert-utility signal.** Per-unit activation rates over a calibration set give a pruning/ranking signal — the same signal used by [nested-moe](nested-moe.md) to pick which rank-1 experts to drop.

## Gotchas & tricks

- **Kernel support is the bottleneck.** Fused dense matmul beats unstructured sparse matmul on current GPUs up to surprisingly high sparsity (~70%). Structured block-sparse kernels (e.g. 2:4 sparsity) help but reduce the achievable sparsity fraction.
- **Activation distribution matters.** SwiGLU and GELU gates are smoother than ReLU, so the natural sparsity is lower and thresholding is lossier. ReLU-variants (ReGLU, SwiGLU-ReLU) are more sparsity-friendly.
- **Quality falls off sharply past a point.** The top-$K$ gates account for most of the output, but the tail isn't noise — it carries real information. Aggressive thresholding (K < 20% of hidden units) breaks reasoning and long-context tasks first.
- **Composes awkwardly with MoE.** In a model with explicit MoE layers, adding activation sparsity inside each expert's gated MLP double-sparsifies. Fine if you have the kernel budget; not always a win.

## Sources

- Paper: *A Gated MLP Is a Mixture of Rank-1 Experts* — 2026 — [arXiv:2612.23584](https://arxiv.org/abs/2612.23584) — makes the routing-equivalence explicit.
- Paper: *ReLU Strikes Back: Exploiting Activation Sparsity in Large Language Models* — Mirzadeh et al., 2023 — original ReLU-sparsity exploitation at LLM scale.
- Paper: *Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time* — Liu et al., 2023 — predictor-guided activation sparsity.
