# MiniMax Sparse Attention 2 (MSA2)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Two-branch block-sparse attention used in MiniMax-M4. A **cheap index branch** scores causal context at **16-token block granularity** and selects the **top-128 blocks (2,048 tokens)** for each query. The **main branch** runs exact softmax attention only over the selected tokens. The index for layer $n$ is computed at layer $n-2$ (two-layer lookahead), so index latency hides behind main-branch compute. Used from pre-training onward, not retrofitted at context-extension time — enabling 1M-token context with compute scaling well below full attention.

**Prereqs:** [attention.md](../fundamentals/attention.md), [multi-head-attention.md](./multi-head-attention.md)
**Related:** [mla.md](./mla.md), [qk-norm.md](./qk-norm.md)

---

## What it is

Full softmax attention over a 1M-token context is prohibitive even on sparse-MoE models — not for parameters, but for attention compute (quadratic in sequence length) and KV-cache memory (linear in sequence length per layer). MSA2 cuts attention compute by selecting a small fraction of tokens per query to attend to exactly, while keeping the architecture end-to-end differentiable.

The move: split attention into two differently-shaped branches, where one is cheap and decides what the other reads.

## How it works

**Index branch (cheap).**
- 16 query heads, 1 key head.
- Head dimension 128; keys are 4× compressed before being written to the index cache.
- For each query token, the index branch computes block-level similarity scores against **16-token blocks** of causal context.
- Selects the top-128 blocks (= 2,048 tokens). This is the retrieval set for the main branch.

**Main branch (expensive but narrow).**
- 128 query heads, 1 KV head, head dimension 256, RoPE on 64 of the dims.
- Computes exact softmax attention over the 2,048 selected tokens only.
- Output is the usual weighted sum of values; the index branch is purely a selection mechanism, not part of the attention output.

**Two-layer lookahead.**
- Block selection for layer $n$ is computed at layer $n-2$.
- This hides index-branch latency behind the main-branch compute of the two intervening layers.
- Pre-training uses sparse attention from scratch at 24K sequence length — the model learns to live with sparse context from token 1.

**Kernel tricks (MiniMax-M4).**
- The MSA2 kernel uses **speculative online softmax** — roughly 10% kernel-level speedup.
- A **standalone indexer** running on a reserved stream saves ~10% end-to-end latency with < 2% throughput loss.

## Why it matters

- **Unlocks 1M context at training time, not just inference.** Because selection happens from pre-training, the model learns to use sparse context natively; context extension to 192K then 1M in mid-training continues the same regime.
- **Different scaling from MLA.** MLA shrinks the per-token KV cache; MSA2 shrinks the per-query attention compute by not attending to most tokens. They stack — a model could use MLA and MSA2 together on different axes.
- **Compatible with SSD KV offload.** Because the main branch only needs 2,048 tokens per query, the full KV cache can live off-HBM (MFlashKV) and be prefetched block-by-block.
- **Precedent for structured sparse attention at frontier scale.** Earlier block-sparse attention methods (BigBird, Longformer) existed but weren't the default for frontier-scale LLMs.

## Gotchas & tricks

- **Block-level granularity trades locality.** 16-token blocks mean a single very-relevant token may drag 15 near-irrelevant tokens with it. Smaller blocks (e.g. 4) reduce waste but increase indexer cost.
- **2,048 retrieved tokens is a hyperparameter cliff.** Below ~1,024, quality on long-context benchmarks degrades sharply (per the paper's framing); above ~4,096, the main-branch cost dominates again.
- **Two-layer lookahead has a cold-start.** Layers 1–2 can't see the index selection; the first four layers of MiniMax-M4 are dense attention precisely for this reason.
- **Index-branch key compression matters.** 4× key compression saves index-branch memory but risks selecting blocks that look relevant in the compressed space and aren't in the full space. The paper tunes this; naïve compression loses quality.
- **Not a drop-in replacement for standard attention kernels.** Needs a kernel that implements block-level selection and the two-branch flow efficiently. MiniMax open-sources theirs.

## Sources

- Paper: *MiniMax-M4: Scaling Model Intelligence Under Compute Constraints* — MiniMax, 2026 — [arXiv:2612.11484](https://arxiv.org/abs/2612.11484) — introduces MSA2.
- Lineage: MSA2 is the second iteration; MSA1 appeared in an earlier MiniMax model release.
