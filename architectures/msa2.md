# MiniMax Sparse Attention 2 (MSA2)

*Depth — hardware-co-designed sparse attention for frontier-scale long-context LLMs.*

**TL;DR:** MSA2 is MiniMax's second-generation sparse attention, split into a **Main Branch** that does shared-KV multi-query attention over the selected blocks and an **Index Branch** that scores blocks with low-precision ops. A **2-layer lookahead** moves block indexing and KV loading off the critical path. Co-designed with custom FP8 kernels and the MagiSparse context-parallel training system. Vs. MiniMax-M3: 4× smaller per-token-per-layer KV cache, 4.48× sparse-attention TFLOP/s in FP8 prefill, 8× in decoding.

**Prereqs:** [attention](../fundamentals/attention.md), [multi-head-attention](multi-head-attention.md)
**Related:** [_sparse-attention](_sparse-attention.md), [mla](mla.md), [../quantization/fp8.md](../quantization/fp8.md)

---

## What it is

A sparse-attention design with three load-bearing choices, each attacking a different bottleneck:

1. **Main Branch — shared-KV multi-query attention.** The branch that actually computes attention over the selected blocks shares K and V across heads (MQA-style), collapsing HBM reads per block from $H \times$ to $1\times$.
2. **Index Branch — low-precision scoring.** Block relevance is scored with low-precision ops (not full precision), so the selection step is near-free on the FP8 kernels MSA2 ships.
3. **2-layer lookahead.** The index for layer $\ell+2$ is computed while layer $\ell$ attends, so block indexing and KV loading never block the critical path.

Everything runs inside custom FP8 kernels, and training is orchestrated by MagiSparse — a context-parallel system matched to the branch layout.

## How it works

Given queries $Q$ and keys/values organized into blocks of size $B$:

1. **Score** — the Index Branch computes a compact relevance score per block in low precision. Shared K means one score vector per block, not per head.
2. **Select** — top-$k$ blocks per query (or per block-group of queries).
3. **Load + attend** — the Main Branch gathers the selected blocks' shared K/V from HBM and runs MQA-style attention. Shared K/V means a single cache-line per block, across all heads.
4. **Pipeline** — while step 1–3 run for layer $\ell$, the Index Branch for layer $\ell+2$ is already executing on the next microbatch; the lookahead depth of 2 is enough to hide indexing latency without blowing memory.

The per-token-per-layer KV cache stores only the shared K and V streams, not per-head K/V, giving the 4× cache reduction over MSA/M3.

## Why it matters

- **Theoretical sparsity ≠ practical speedup.** Prior sparse-attention literature often reported FLOP savings that didn't translate to wall-clock because the memory pattern didn't match GPU cache lines. MSA2 is designed for the kernel first.
- **MQA inside a sparse backbone is a stronger compression than either alone.** Sparse attention cuts how many keys you load; shared-KV cuts how much per key. The product is what delivers 8× decode TFLOP/s.
- **Lookahead folds indexing into the compute shadow.** Without it, every sparse-attention step pays an indexing latency proportional to how cleverly you select — a tax that scales badly with model depth. The 2-layer schedule erases it.
- **FP8 end-to-end.** The Index Branch's low precision is the whole point: at FP8, the scoring kernel costs about what a quantized matmul costs, so the index is nearly free.

Reported deltas (vs. MiniMax-M3's attention):

- **KV cache per token per layer**: 4× smaller.
- **Sparse attention TFLOP/s**: 4.48× in FP8 prefill, 8.00× in decoding.
- Quality preserved at frontier-scale long-context training (via MagiSparse).

## Gotchas & tricks

- **Index Branch precision has a floor.** Too-low precision for block scoring surfaces as miss-selections on long-tail content. MSA2 picks the lowest precision that still ranks blocks correctly on ablation — not the absolute lowest.
- **Shared-KV in the Main Branch is MQA, not GQA.** The point is one load per block across all heads; grouping would re-introduce a load-fan-out that weakens the win.
- **Lookahead > 2 layers rarely helps.** More lookahead means more blocks "in flight" — a memory and latency cost that cancels the pipelining benefit past 2.
- **Context parallelism is not optional at frontier scale.** MagiSparse is how MSA2 is actually trained — a vanilla DP/TP schedule leaves most of the branch structure stranded.
- **Not a drop-in for existing training recipes.** Quality parity required training the model with MSA2 from the start (or via careful mid-training conversion); hot-swapping into a dense checkpoint loses quality.

## Sources

- Paper: *MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale* — MiniMax et al., 2026 — [arXiv 2612.07395](https://arxiv.org/abs/2612.07395).
- Predecessor: *MiniMax-M3* technical report — baseline for the reported KV-cache and TFLOP/s deltas.
- Context: *Native Sparse Attention (NSA)* — DeepSeek, 2025 — closest contemporaneous hardware-aware sparse-attention baseline.
