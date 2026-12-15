# Sparse Attention

*Taxonomy — ways to compute self-attention over fewer than $O(N^2)$ query-key pairs while keeping quality close to dense attention.*

**TL;DR:** Dense softmax attention is $O(N^2)$ in sequence length, which breaks long-context LLMs and video DiTs. Sparse attention trades exactness for compute by skipping most query-key dot products. The modern family splits along two axes: **which pairs survive** (fixed pattern vs learned routing) and **what happens to the pairs that don't** (dropped entirely vs cheaply approximated). "Mixture-of-regions" variants (approximate instead of drop) are the newest branch and currently dominate video diffusion.

**Related taxonomies:** [_linear-attention](_linear-attention.md), [_positional-encoding](../fundamentals/_positional-encoding.md)
**Depth files covered here:** [frame-attention](frame-attention.md) · [mla](mla.md)

---

## The problem

Self-attention over a sequence of length $N$ computes $N \times N$ pairwise affinities. Two regimes hit the quadratic wall first:

- **Long-context LLMs** — 100k+ token prompts, especially at decode.
- **Video / 3D generative models** — spatiotemporal sequences of tens of thousands of tokens, mostly during training and generation.

Dense attention is a strong baseline because the softmax is non-local — every token can in principle attend to every other — but most of those affinities are tiny in practice. Sparse attention exploits that redundancy.

## The shared pattern

Every variant answers two questions:

1. **Selection:** which query-key pairs get a real dot product?
2. **Residual handling:** what about the pairs that didn't get selected?

Older methods (block-sparse, strided, sliding-window) answer (1) with a fixed pattern and (2) by dropping the rest. Newer methods either learn the selection (routed) or replace the drop with a cheap approximation ("mixture of regions"). All of them include the diagonal / local-window pairs, because attention sinks and neighbor interactions cannot be omitted without quality collapse.

## Variants

| Technique | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| **Sliding-window** (no depth file yet) | each token attends to a local window of width $w$ | kills long-range dependencies | tasks with local structure (local LM pretraining) |
| **Block-sparse** (no depth file yet) | fixed block-level mask (e.g. Longformer, BigBird) | hand-designed pattern, no routing | long-document encoder tasks |
| **Routed / top-k** (no depth file yet) | learn per-query routing to top-k blocks | routing network cost | general long-context LLMs |
| [frame-attention](frame-attention.md) | mixture-of-regions: route top-k, approximate the rest | reconstruction quality of approximated blocks | video diffusion transformers |
| [mla](mla.md) | compress KV cache into low-rank latent (not sparse in attention pattern, orthogonal) | different axis entirely | long-context LLM decode |

## How to choose

- **Video DiT inference** — [frame-attention](frame-attention.md) or a mixture-of-regions variant. Dropping blocks hurts motion coherence; approximating them is better.
- **Long-context LLM encode** — block-sparse (Longformer-style) is still the simplest; routed variants help at 100k+.
- **Long-context LLM decode** — orthogonal problem: the win is in KV compression ([mla](mla.md)), not in sparsifying the attention pattern itself.
- **Short sequences (< 4k)** — do not use sparse attention; dense is faster on modern hardware because FlashAttention is memory-bound and already near-optimal.

## Adjacent but distinct

- [_linear-attention](_linear-attention.md) — removes the softmax so attention becomes $O(N)$. Different family: linearize the kernel vs skip pairs.
- [mla](mla.md) — reshapes the KV cache for cheaper decode. Dense attention pattern, compressed KV.
- FlashAttention — exact dense attention with optimal memory. Not sparse; just a better kernel.

## Sources

- Paper: *Frame Attention* — Du et al., 2026 — mixture-of-regions sparse attention for video DiTs. See [frame-attention](frame-attention.md).
- Paper: *Longformer: The Long-Document Transformer* — Beltagy et al., 2020 — sliding-window + global attention.
- Paper: *Big Bird: Transformers for Longer Sequences* — Zaheer et al., 2020 — random + window + global pattern.
- Paper: *Reformer* — Kitaev et al., 2020 — LSH-based routed attention.
