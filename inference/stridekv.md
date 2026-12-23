# StrideKV
*Depth — periodic batched KV retrieval for long-context decoding.*

**TL;DR:** Query-aware KV retrieval (ShadowKV, Quest, HawkEye) serialises batches because each sequence retrieves its own indices every step. At 60K context that step can take 77% of decoding time. StrideKV retrieves on a fixed stride (every S decode steps) and shares the retrieved index set across the batch, restoring dense attention most of the time with near-zero accuracy cost.

**Prereqs:** [attention](../fundamentals/attention.md), [multi-head-attention](../architectures/multi-head-attention.md)
**Related:** [inference/README](README.md)

---

## What it is

A long-context KV cache management policy for batched decode. Replaces per-token per-sequence retrieval with periodic batch-shared retrieval: "every S tokens, for the whole batch, pick which K entries to attend to; keep that choice until the next stride."

## How it works

Per decode step:

```
if step % S == 0:                  # retrieval step (shared across batch)
    for each layer:
        scores = retrieval(query_pooled, keys_full)
        top_k_idx = topk(scores, K)
        batch_shared_idx = union_or_pool(top_k_idx across batch)
else:                              # dense attention over cached indices
    attend(queries, keys[batch_shared_idx], values[batch_shared_idx])
```

Key design points:
- **Stride S** is small enough that staleness doesn't hurt quality, large enough to amortise retrieval cost.
- **Batch-sharing** forces a single index set for the batch slot — crucial for GPU batched kernels, since per-sequence indices break coalescing and launch batched attention per sequence.
- The retrieval step itself uses the standard query-aware scoring from ShadowKV; the contribution is the *schedule*, not the scorer.

## Why it matters

Prior query-aware KV retrieval traded throughput for memory: good single-sequence latency, catastrophic with batching. StrideKV recovers the batch throughput that production serving (vLLM, SGLang) depends on, while keeping the memory footprint of long-context KV manageable. Reports **34.4–66.0%** decoding-throughput improvement on A100 over ShadowKV across four models, with accuracy within noise on long-context benchmarks.

## Gotchas & tricks

- Stride S must be tuned per workload; the paper's defaults are tied to specific context lengths.
- The batch-shared index set is a union across sequences. Divergent batches (very different queries) widen the set and reduce savings.
- Does not help prefill — benefits are decode-phase only.
- Complementary to speculative decoding: retrieval happens on verify steps regardless of draft length.

## Sources

- Paper: *StrideKV: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache* — Guo, Yuan, Tian, Yu — 2026 — [arXiv:2612.35527](https://arxiv.org/abs/2612.35527)
- Prior art (query-aware KV retrieval): ShadowKV, Quest, HawkEye.
