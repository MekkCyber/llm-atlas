# AttnRes — Attention Residuals

*Depth — replace the standard residual sum with a learned, per-token softmax weighting over earlier layer representations across depth.*

**TL;DR:** Standard transformers compute $h_{\ell+1} = h_\ell + f_\ell(h_\ell)$ — a fixed sum of the previous hidden state and the current sublayer. **AttnRes** instead *learns a per-token mixing* over the hidden states of *all previous layers in the current block*, with weights from a softmax over a learned pseudo-query projected against RMS-normed previous representations. Introduced in **AliceAI-Foundation-80B-A3B-Base** (2026); implemented as **Block AttnRes** with 8-layer blocks (an attention sublayer and an MoE sublayer each counting as one layer, so one block spans four transformer blocks).

**Prereqs:** [transformer-block](transformer-block.md), [_normalization](_normalization.md)
**Related:** [../case-studies/aliceai-foundation](../case-studies/aliceai-foundation.md)

---

## What it is

A residual-connection mechanism that replaces the rigid $h_{\ell+1} = h_\ell + f_\ell(h_\ell)$ with a **learned depth-mixing**: at layer $\ell$ inside a block, the input is a *softmax-weighted combination* of the block's previous hidden states, not just the immediately preceding one.

The motivation: not every layer benefits equally from the immediately preceding layer's output. Different tokens may benefit from different depth sources — early-block features for syntactic tokens, deeper features for semantic ones. A fixed scalar residual flattens this; a learned per-token mixing lets the model pick.

## How it works

### Per-layer mixing (inside a block)

Let $h_1, h_2, \ldots, h_\ell$ be the hidden states of the preceding layers within the current block (Block AttnRes uses blocks of 8 layers, where "layer" includes attention and MoE sublayers separately). To compute $h_{\ell+1}$:

```
# 1) RMS-normalize each previous hidden state (block context)
h_i_norm = RMSNorm(h_i)              for i = 1..ℓ

# 2) Produce a learned pseudo-query q_ℓ (small learned vector per depth position)
q_ℓ = learned pseudo-query at this layer

# 3) Score: dot(q_ℓ, h_i_norm) for each i
scores_i = <q_ℓ, h_i_norm>

# 4) Softmax across depth
α_i = softmax_i(scores_i)

# 5) Mix the depth representations
mixed = Σ_i α_i * h_i

# 6) Apply the sublayer with the mixed input as residual
h_{ℓ+1} = mixed + f_ℓ(mixed)        # or similar; exact form in paper
```

The mixing weights are **per token** (the softmax is computed independently at each sequence position), and **per layer** (the pseudo-query is different at each depth position). The result is a lightweight learned shortcut over the block's depth.

### Block AttnRes

Rather than mixing across *all* preceding layers (which would be expensive at depth 48), AliceAI's implementation chunks depth into **8-layer blocks**. A block spans **four transformer blocks** (attention + MoE counted separately). Mixing happens *within* a block; blocks are joined by a standard residual at their boundaries.

This is the classic bandwidth-vs-cost tradeoff for depth-mixing: more layers per block → richer mixing, more compute; fewer → cheaper, closer to a standard residual.

### What stays the same

- **Pre-norm sublayers** inside each layer.
- **FFN / attention** computation is unchanged — only the *input* to each sublayer changes.
- **Block-to-block boundaries** carry a standard residual, preserving the overall depth.

## Why it matters

- **A learned alternative to a fixed residual.** The residual sum is the oldest moving part of transformers; proposing a learned replacement at MoE frontier scale is novel.
- **Validated at 80B MoE scale.** AliceAI-Foundation's full pretraining uses AttnRes end to end; this is not a small-scale demo.
- **Per-token, per-depth weighting.** Token-level flexibility is more fine-grained than architectures that only switch routing (MoE) or attention variant (hybrid attention).
- **Composes with pre-norm, RMSNorm, and MoE.** The surrounding machinery is standard; AttnRes replaces one wire, not the whole block.

## Gotchas & tricks

- **Block size tunes the cost.** 8-layer blocks are AliceAI's choice; larger blocks increase mixing compute (softmax over more positions) at the expense of a modest quality lift.
- **Pseudo-query parameter count is tiny.** Per-layer, per-depth, a single vector of hidden dim — negligible compared to MoE experts.
- **Softmax inside the depth axis adds a small latency.** At decode time, the mixing is per token per layer; cache the RMS-normed earlier hidden states to avoid recomputation.
- **Not a long-range shortcut.** Block AttnRes does not mix across block boundaries; if you want cross-block depth mixing, you need a different design (e.g. a global learned depth mixer).
- **Interacts with dropout and layer scaling.** Any prior tricks that modulated the residual (e.g. layer-wise LR decay, ResPostNorm) need re-tuning — the residual is no longer a bare add.
- **Ablations in the paper show a clear gain.** The paper reports the AttnRes variant improving against a bare-residual baseline at equal parameter count; magnitude depends on block size.

## Sources

- Paper: *AliceAI-Foundation-80B-A3B-Base* — Yandex, 2026 — arXiv:2611.34529. Introduces AttnRes and Block AttnRes, and ablates them against a standard residual baseline at 80B MoE scale.
