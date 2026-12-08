# Sparse Attention

*Taxonomy — attention variants that reduce the per-query work by not attending uniformly to every key.*

**TL;DR:** Full attention is $O(n^2)$ in both FLOPs and memory traffic, and KV cache at long context dwarfs weights. Sparse attention breaks the quadratic by **dropping keys** (block/window/selected-key sparsity), **replacing keys** (compressed or latent summaries), or **reallocating precision across keys** instead of dropping any. The dominant design axis today is *hardware co-design*: an algorithm that saves FLOPs but blocks the GPU's memory-access pattern loses to dense attention in wall-clock. Modern frontier recipes (NSA, MSA, MSA2) therefore couple sparsity choice with block-aligned kernels, low-precision scoring, and pipelined indexing.

**Related taxonomies:** [_moe](_moe.md), [_normalization](_normalization.md)
**Depth files covered here:** [msa2](msa2.md) · [lod-attention](lod-attention.md) · [mla](mla.md) (latent-compression cousin)

---

## The problem

For sequence length $n$, hidden size $d$, head dim $d_h$, standard attention requires:

- $O(n^2 \cdot d)$ FLOPs per layer.
- $O(n \cdot H \cdot d_h)$ KV-cache bytes per layer, read in full on every decode step.

At $n \ge 32$K, the KV-cache memory traffic — not the FLOPs — dominates decode cost. Naive sparsity (attend to a subset of keys) saves FLOPs, but if the keys aren't contiguous in memory, the GPU still pays the full cache-line cost and decode latency barely moves. Any practical sparse-attention design has to solve both the information-theoretic problem (which keys matter?) and the systems problem (can the hardware actually skip the rest?).

---

## The shared pattern

Every sparse-attention variant is a pair of choices:

1. **Selection rule** — which keys does each query see? (Fixed pattern, learned sparsity, latent compression, or variable precision.)
2. **Kernel/layout** — how is the selection expressed in memory so the GPU can skip the unused keys? (Block-contiguous, head-shared, pipelined, etc.)

The kernel side is why "sparse" papers that stayed on paper fail in production — the selection must be expressible as a block or share work across heads/tokens, or the savings evaporate.

---

## Variants

| Technique | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| **Fixed sliding-window** (Longformer, Mistral) — *no depth file yet* | Each token attends to a local window | Loses global context without a parallel global head | Local reasoning / streaming / ultra-long context with sentinel tokens |
| **Block / BigBird sparsity** — *no depth file yet* | Random + local + global blocks | Random part breaks caching | Pre-FlashAttention baselines |
| **Native Sparse Attention (NSA)** — *no depth file yet* | Learned block selection with block-aligned kernels | Training-time selection noise | Training-from-scratch frontier LLMs |
| [**MiniMax Sparse Attention 2 (MSA2)**](msa2.md) | Shared-KV main branch + low-precision index branch + 2-layer lookahead pipeline | Two-branch complexity | Frontier long-context under FP8 serving |
| [**Level of Detail Attention**](lod-attention.md) | Allocate per-key *precision* instead of dropping keys | Variable-precision kernels needed | Preserving long-tail signal under same FLOP budget |
| [**MLA**](mla.md) (latent compression cousin) | Replace per-head K/V with one shared low-rank latent | Needs decoupled RoPE and absorbed-projection kernel | KV-cache-bound decode at long context |

---

## How to choose

- **Pure FLOP savings at train time:** NSA-family learned-block sparsity. Hardware-aware at the block level.
- **KV-cache-bound decode:** MLA (latent compression) or MSA2 (sparsity + MQA Main Branch). Both collapse the per-token cache.
- **Keep quality on long-tail content:** LoD (resolution allocation) — sparsity's hard-cutoff error is the worst failure mode for rare but important keys.
- **FP8 end-to-end:** MSA2 was co-designed for FP8 kernels; most other sparse variants need adaptation.

Frontier labs stack: latent compression (MLA-style) for the cache × block sparsity (MSA2-style) for the compute × FP8 quantization for both. Each piece saves a different bottleneck.

---

## Adjacent but distinct

- **Attention linearization** (Linformer, Performer, Linear Attention, Mamba-style SSM) replaces the softmax, not the key set. Fundamentally different cost model — belongs in its own category, not here.
- **Speculative decoding** and **continuous batching** attack decode cost at the serving layer, orthogonal to the attention primitive.
- **[MoE](_moe.md)** is the FFN-side analogue (sparse experts per token) of what sparse attention does on the attention side.

---

## Sources

- Paper: *Longformer: The Long-Document Transformer* — Beltagy, Peters, Cohan, 2020, [arXiv 2004.05150](https://arxiv.org/abs/2004.05150).
- Paper: *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention* — DeepSeek, 2025.
- Paper: *MiniMax Sparse Attention 2* — MiniMax et al., 2026, [arXiv 2612.07395](https://arxiv.org/abs/2612.07395) — frontier-scale hardware-co-designed sparse attention.
- Paper: *Level of Detail Attention: Allocating Resolution Instead of Sparsity* — Shimose, Cheah, 2026, [arXiv 2612.06330](https://arxiv.org/abs/2612.06330) — the resolution-allocation alternative to drop-keys sparsity.

---

## Conventions

- **Filename:** `_sparse-attention.md` (leading underscore — taxonomy).
- **Folder placement:** `architectures/`, same level as [_moe](_moe.md).
- **Scope:** only variants that preserve softmax attention but reduce per-query work. Linearized attention and SSMs get their own taxonomy.
