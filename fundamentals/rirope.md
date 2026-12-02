# RiRoPE (Position Reindexing for Sparse Attention)
*Depth — rewriting the position index of each query's *selected* tokens so RoPE sees in-distribution distances, even under sparse attention.*

**TL;DR:** Sparse attention methods (top-K over a block, learned selection, routed attention) usually keep RoPE as-is. But RoPE was trained with contiguous past tokens — under sparsity, a query can end up attending to tokens 2000 positions away that it never trained to look at at that distance. RiRoPE reindexes the selected tokens to consecutive positions in their original order, capping the attended positional distance by the attention budget rather than the sequence length. Trained end-to-end (not just at inference) and paired with fused rotation kernels. On OLMo-3-7B continued pretraining: beats sparse-RoPE+YaRN on RULER / HELMET at 64K and retains ~90% of its 64K RULER score at 512K zero-shot.

**Prereqs:** [rope.md](rope.md), [attention.md](attention.md)
**Related:** [_positional-encoding.md](_positional-encoding.md), [dca.md](dca.md), [../architectures/mla.md](../architectures/mla.md)

---

## What it is

A position-handling rule for *sparse* attention: given the subset of keys/values a query $q_m$ actually attends to, re-number those positions to $0, 1, 2, \ldots, B-1$ (where $B$ is the attention budget) **preserving their original order**. Apply RoPE with these reindexed positions instead of the absolute ones.

Query-specific — each query sees a different reindexed set.

## How it works

```
query q at absolute position m
selected tokens k_{i1}, k_{i2}, ..., k_{iB}   (i1 < i2 < ... < iB,  all ≤ m)

for each selected key k_{ij}:
    reindexed position  p'_j = j - 1           (j = 1 .. B)
    rotate k_{ij} by RoPE(p'_j)
rotate q by RoPE(B - 1)                         (query sits at the top of its own index)
compute attention over the reindexed set
```

Distances the dot product sees are now bounded by $B$, not by sequence length.

Training-time, not inference-only. The authors show that applying reindexing *only at inference* gives smaller gains — the model needs to learn under the reindexing to really benefit.

Query-specific rotations are expensive on GPU because each query needs its own rotation schedule. RiRoPE introduces:
- **Structure-aware rotation reuse** — identical reindexings share rotation tensors across queries.
- **Fused RoPE kernels** — rotation and attention happen in one kernel pass.

## Why it matters

RoPE's length-generalization story has produced many fixes (YaRN, NTK-aware, DCA), all targeting *dense* attention. Sparse attention is now the dominant long-context strategy (Longformer, Mistral sliding-window, routed/selective attention) and its distance distribution is fundamentally different — rare long-range jumps with no intermediate distances. RiRoPE is the first fix *specifically for sparse attention* and the first to show that the reindexing has to be a training signal, not an inference patch.

## Gotchas & tricks

- Zero-shot length extrapolation (train at 64K, test at 512K) works because the distance distribution under reindexing never depended on sequence length in training — only on $B$. Keep $B$ fixed across lengths.
- Reindexing alone doesn't help on dense attention — distances aren't the bottleneck there. RiRoPE is paired specifically with a sparse-attention backbone.
- Query-specific rotations are the latency cost. Structure-aware kernels make them affordable, but naive implementations lose most of the win.

## Sources

- Paper: Native Position Reindexing for Sparse Attention — Qiu, Li, Wan et al. — arXiv:2611.37952 — [AlphaXiv](https://www.alphaxiv.org/abs/2611.37952)
- Code: github.com/Tencent-Hunyuan/RiRoPE
