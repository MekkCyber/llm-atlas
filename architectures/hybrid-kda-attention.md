# Hybrid KDA + full attention (3:1 pattern)

*Depth — interleave Kimi Delta Attention layers with full-attention layers in a 3:1 ratio to keep most layers KV-cache-free while retaining a handful of full-attention layers for global recall.*

**TL;DR:** **Kimi Delta Attention (KDA)** compresses token history into a **fixed-size state matrix** (per-row decay coefficient) instead of a growing KV cache — great for long context memory, weaker on exact long-range recall. Full attention is the reverse. **AliceAI-Foundation-80B-A3B-Base** interleaves them: of 48 layers, **36 KDA + 12 full**, in a repeating pattern of **three KDA followed by one full attention**. The full-attention layers rescue long-range recall; the KDA layers keep the KV cache flat.

**Prereqs:** [multi-head-attention](multi-head-attention.md), [_normalization](_normalization.md)
**Related:** [mla](mla.md), [../case-studies/aliceai-foundation](../case-studies/aliceai-foundation.md)

---

## What it is

A layer-interleaving design for the attention stack. Not every layer needs the same attention; the model gets:

- **Most layers (KDA)**: carry a fixed-size recurrent state across tokens. Memory does not grow with sequence length.
- **A minority of layers (full attention)**: a growing KV cache, but exact long-range recall preserved.

The 3:1 ratio (AliceAI-Foundation's choice) is the main architectural knob. One full-attention layer after every three KDA layers.

## How it works

### KDA — Kimi Delta Attention (brief)

KDA, introduced in Kimi 1.x, stores history as a **matrix-valued state** $S_t \in \mathbb{R}^{d_k \times d_v}$ updated with a delta-rule write and a **per-row decay**:

$$
S_t = \mathrm{diag}(\gamma_t) \cdot S_{t-1} + \Delta_t
$$

where $\gamma_t \in [0, 1]^{d_k}$ is a per-row decay vector (not per-head as in Gated DeltaNet). Reading: $o_t = q_t^\top S_t$. The state size is fixed at $d_k \cdot d_v$ — independent of sequence length.

Per-row decay (one scalar per row of the state matrix) is finer-grained than one-scalar-per-head: different "memory channels" age at different rates.

### Full attention (unchanged)

Classical multi-head attention with full KV cache. Exact dot-product scores over all prior tokens.

### The 3:1 pattern in AliceAI-Foundation

```
[KDA] [KDA] [KDA] [FULL] [KDA] [KDA] [KDA] [FULL] ... (×12 repeats, 48 layers)
```

- 36 KDA + 12 full = 48 attention layers.
- KV cache: only the 12 full layers hold a growing cache. Total KV memory ≈ $12 / 48 = 25\%$ of a pure-full-attention model at the same depth.
- Global recall: the 12 full-attention layers still see the whole context.

### Why 3:1

Empirical tradeoff:

- **More full attention (lower KDA ratio):** larger KV cache, better recall, slower long-context inference.
- **More KDA (higher KDA ratio):** smaller cache, more state compression, possible recall degradation.

3:1 was the paper's operating point after ablation. The exact ratio is architecture-and-context-length-dependent; in another context budget, 7:1 or 2:1 might be better.

## Why it matters

- **KV cache is the long-context bottleneck.** 25% of the memory of full attention at 48 layers, without losing the capability for exact long-range recall.
- **A composable design.** The hybrid pattern is independent of the backbone (MoE vs dense), the position encoding (RoPE vs NoPE), and the specific linear-attention variant (KDA vs Gated DeltaNet vs Mamba-style).
- **Validated at 80B MoE scale under 256K context.** AliceAI-Foundation runs this pattern end to end and extends to 256K context, giving it real-world evidence.
- **A route past the "linear attention has worse recall" ceiling.** Instead of trying to make the linear block better at recall, keep enough full-attention layers to not need it.

## Gotchas & tricks

- **Which layers are full matters, not just how many.** Placing full-attention layers at specific depths (early / late / evenly spaced) changes behavior. Even spacing (every 4th) is the paper's choice.
- **Decay-coefficient parameterization is the crux of KDA.** Per-row decay is what makes KDA retain usable memory across long spans; a less expressive decay (per-head) can collapse to Gated DeltaNet failure modes.
- **Positional encoding must match both layer types.** RoPE in full layers, implicit via state dynamics in KDA layers. If you add RoPE naively to KDA layers you break the recurrence.
- **Long-context eval needs long-context eval sets.** The 3:1 pattern wins at 32K+ context; at 8K it's a tie or slight loss vs full attention. Evaluate where the design is meant to win.
- **Inference kernels differ.** KDA layers run a recurrent update; full layers run attention. Serving code needs both kernels; mixing them well is a non-trivial engineering lift.
- **Not the same as sliding-window hybrids.** Sliding-window-plus-full layouts (e.g. Gemma-2) use **local** full attention; KDA layers are **recurrent-linear**, a different family.
- **Don't confuse with MLA.** [MLA](mla.md) compresses the KV cache within full attention; KDA replaces the attention form itself. Both can coexist in principle, but AliceAI uses KDA alone for its non-full layers.

## Sources

- Paper: *AliceAI-Foundation-80B-A3B-Base* — Yandex, 2026 — arXiv:2611.34529. The 3:1 KDA + full hybrid pattern at 48 layers, 256K context.
- Related: Kimi technical reports introducing Kimi Delta Attention and the per-row-decay matrix-state formulation.
