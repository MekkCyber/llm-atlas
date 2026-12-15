# Async Attention

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A long-context decode technique that **delays attention outputs by K steps**: attention computed at step $t$ writes into step $t+K$ rather than step $t$. The K-step slack lets the K pending attention calls execute in parallel, be batched, or be offloaded to CPU as sparse attention — all while GPU memory stays bounded. ~0.3 pp average accuracy drop vs synchronous attention at 128k–10M context.

**Prereqs:** [multi-head-attention](../architectures/multi-head-attention.md), [attention](../fundamentals/attention.md)
**Related:** [mla](../architectures/mla.md), [dca](../fundamentals/dca.md)

---

## What it is

Autoregressive decode is strictly serial in the attention loop: step $t+1$ cannot start until step $t$'s attention output feeds the residual stream. At long context the attention call *itself* dominates per-step latency because it reads the growing KV cache.

Async Attention breaks the serial dependency by **letting attention outputs arrive K steps late**. The residual at step $t$ receives the attention computed from step $t-K$'s query; step $t$'s query is dispatched asynchronously and its result is picked up at step $t+K$.

## How it works

For K-step delay:

1. At step $t$, dispatch `attn_t = attention(Q_t, K_cache, V_cache)` without blocking.
2. The decoder step at $t$ uses `attn_{t-K}` (already completed) in place of `attn_t` in the residual stream.
3. K attention calls are now in flight simultaneously, so they can be: (a) batched into one bigger matmul, (b) sent to a sparse / CPU execution engine that can tolerate latency, or (c) pipelined with the next K feed-forward blocks.

Because `attn_t` is used K steps *later*, the model sees slightly stale information at every step. The paper's accuracy results say this stale-attention approximation is tight — the base model's attention outputs change slowly enough from step to step that a K-step shift is near-lossless.

Memory stays bounded because the KV cache is still the usual KV cache; only the output of attention is displaced in time. CPU-offloaded sparse execution works because CPU-side latency (tens of ms) is absorbed by the K-step budget.

## Why it matters

- Long-context decode is the dominant inference cost for frontier LLMs; MLA / paged attention reduce KV memory but still have each step wait for its own attention. Async Attention is **orthogonal**: it reduces latency by removing the serial dependency itself.
- Opens the door to heterogeneous attention execution — some heads on GPU with FlashAttention, others on CPU with sparse / low-precision — because the step that uses the result is K ahead of the step that dispatched it.
- Complements [dca](../fundamentals/dca.md) and [mla](../architectures/mla.md): DCA and MLA shape *what* attention does, Async Attention shapes *when* its output is consumed.

## Gotchas & tricks

- K is a bias-variance knob: larger K unlocks more parallelism but increases the staleness and the accuracy drop. The paper's 0.3 pp number is at a specific K; at very large K accuracy collapses.
- Not a drop-in for short context — the serial dependency is not the bottleneck there, and the K-step staleness hurts quality without a compensating speedup.
- Changes the attention mask semantics by K steps, so KV-cache-based speculative decoding needs its draft to also run async or resync at verification.
- The reported latency reduction depends on the base attention kernel: if attention is already linear-time (linearized / state-space hybrid), Async Attention buys less.

## Sources

- Paper: *Async Attention* — Jonas Knupp, Philipp Scholl, Kristian Kersting — Aleph Alpha Research, TU Darmstadt, 2026 — arXiv:2612.13771.
