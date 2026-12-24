# Gated MLP
*Depth — the gated feed-forward block (SwiGLU / GeGLU / GLU) is formally equivalent to a rank-1 Mixture-of-Experts layer.*

**TL;DR:** A gated MLP of hidden width $m$ equals an MoE layer with $m$ **rank-1 experts** under the same gating function. Each hidden unit is one expert; the gate is the router. The equivalence holds for any activation, extends to top-$K$ routing, and recasts the dense-vs-sparse FFN split as a matter of routing granularity rather than architecture.

**Prereqs:** [transformer-block](transformer-block.md), [_moe](_moe.md)
**Related:** [activation-sparsity](activation-sparsity.md), [capacity-factor](capacity-factor.md)

---

## What it is

Modern LLMs put a gated feed-forward block between attention layers:

$$\text{GatedMLP}(x) = W_3 \big(\sigma(W_1 x) \odot (W_2 x)\big)$$

with $W_1, W_2 \in \mathbb{R}^{m \times d}$, $W_3 \in \mathbb{R}^{d \times m}$, hidden width $m$, elementwise activation $\sigma$ (SiLU → SwiGLU, GELU → GeGLU, etc.). The paper's observation is that this is *exactly* an MoE layer where each hidden unit is a rank-1 expert.

## How it works

Let $u_i = (W_1)_i$, $v_i = (W_2)_i$, $w_i = (W_3)_{:,i}$ denote the $i$-th rows / columns. Expanding the Hadamard product:

$$\text{GatedMLP}(x) = \sum_{i=1}^{m} \sigma(u_i^\top x) \cdot (v_i^\top x) \cdot w_i = \sum_{i=1}^{m} g_i(x) \cdot E_i(x)$$

where

- **Router** $g_i(x) = \sigma(u_i^\top x)$ — a scalar gate per hidden unit, exactly one of the MoE routing-score shapes.
- **Rank-1 expert** $E_i(x) = (v_i^\top x) \cdot w_i$ — a bilinear-rank-1 map $\mathbb{R}^d \to \mathbb{R}^d$.

The MoE layer is the same sum with potentially higher-rank experts and a different router. Claim-by-claim:

- **Any activation.** $\sigma$ can be anything — including the identity (plain GLU). The algebra is unchanged.
- **Top-$K$ routing ≡ activation sparsity.** Keeping only the top-$K$ gates $g_i(x)$ and zeroing the rest ≡ an MoE layer that routes to $K$ experts. Active ReLU in a dense FFN is a special case where sparsity is input-dependent.
- **Rank bump = coarser experts.** Raising expert rank $r > 1$ bundles $r$ hidden units per expert. The "few big experts" (Mixtral) vs "many small experts" (DeepSeekMoE) debate is the rank-bundling axis.

## Why it matters

- **Unifies dense and sparse FFNs.** The usual framing — "MoE replaces the MLP with a sparse version" — is misleading. The MLP was already a sum over experts; MoE just picks a subset explicitly instead of weighting them continuously.
- **Suggests principled MoE compression.** If the dense MLP is $m$ rank-1 experts, ranking and merging low-utility hidden units is a well-defined MoE pruning operation. Several post-hoc MoE-ification methods use exactly this view.
- **Explains convergence of SwiGLU variants.** GeGLU, SwiGLU, ReGLU, Bilinear GLU differ only in $\sigma$ — i.e., in router nonlinearity. Their empirical closeness is predicted by the equivalence.
- **Connects activation sparsity to MoE routing.** Dynamic top-$K$ over hidden units is MoE routing. [activation-sparsity](activation-sparsity.md) exploits this at inference.

## Gotchas & tricks

- **Not an efficiency claim by itself.** The equivalence is algebraic, not computational. Running a gated MLP as a sum over $m$ experts is slower than the fused matmul form unless you actually sparsify the gates.
- **Router shape differs from learned routers.** Classical MoE routers use softmax or sigmoid over a *projection* $Rh$; the gated-MLP router uses $\sigma(W_1 x)$, which has no cross-expert normalization. In practice this just means the gates are unnormalized — fine for the equivalence, matters for load-balancing analysis.
- **Rank-1 ≠ weak.** A sum of $m$ rank-1 experts has full-rank input-output behavior for $m \geq d$. The "rank-1" refers to each expert individually.
- **Doesn't make dense MLPs sparse.** A dense gated MLP with positive gates everywhere activates all $m$ experts at every token. The equivalence is a reinterpretation, not a sparsification.

## Sources

- Paper: *A Gated MLP Is a Mixture of Rank-1 Experts* — 2026 — [arXiv:2612.23584](https://arxiv.org/abs/2612.23584)
- Related: *GLU Variants Improve Transformer* — Shazeer, 2020 — SwiGLU and friends.
- Related: *Outrageously Large Neural Networks (Sparsely-Gated MoE)* — Shazeer et al., 2017.
