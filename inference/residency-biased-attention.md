# Residency-Biased Attention (RBA)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A streaming-attention scheme for 1M-token context on tiny-RAM devices: **score a compact index of the full KV history** using an earlier layer's state, add a residency bonus to blocks already in RAM, and prefetch misses while earlier layers compute. Introduced in Millie 2, part of the stack that runs a 177B MoE at 1M context on an iPhone 18 Pro at 9.9 tok/s.

**Prereqs:** [../architectures/_moe.md](../architectures/_moe.md), [../architectures/mla.md](../architectures/mla.md)
**Related:** [expert-streaming.md](./expert-streaming.md) · [dynamic-expert-sparsification.md](./dynamic-expert-sparsification.md)

---

## What it is

KV cache at 1M tokens blows past any phone-class RAM budget. Classical fixes (MLA, GQA, quantization) reduce the per-token footprint but still require every block to be touched per decode step. **Residency-Biased Attention** instead treats KV blocks as a *cache* with *locality*: look up only the blocks likely to matter, prefer blocks already in RAM when near-ties occur, and fetch the rest asynchronously.

It is structurally the KV analogue of [expert-streaming](./expert-streaming.md): both do predict-then-prefetch with a residency bonus, one over experts and one over KV blocks.

## How it works

For each decoding step:

1. **Compact history index**. Keep a down-projected summary of each KV block (a few hundred bytes per block), always resident in RAM.
2. **Score the index**. An earlier layer's hidden state scores the index to get a per-block relevance score — this gives a candidate set of blocks to actually attend to.
3. **Residency-biased top-M selection**. Add a small bonus to blocks currently resident in RAM; take the top-M after the bonus.
4. **Async fetch misses**. Non-resident winners are enqueued from storage; the fetch is scheduled during earlier layers' compute so it finishes before the attention step needs it.
5. **Attention over the retrieved set**. Standard softmax or linear attention, but only over the M retrieved blocks.

Training: the *shared scales* of the fixed-compressed weights are fine-tuned under the same selection constraints used on-device. The model learns to work with the reduced attention span introduced by top-M selection.

## Why it matters

- **1M-token context on consumer hardware.** No other method achieves this on phone-class RAM today.
- **Graceful degradation**: residency bias is a soft preference, so quality degrades smoothly if the fetch misses; no hard pipeline stalls.
- **Composable** with MLA / GQA and with model-level KV compression — RBA is about *which* blocks you touch, not *what* each block costs.
- **Measured numbers**: 14.1 tok/s at short context, 9.9 tok/s on a 1M-token QA task, close to the parent model's quality on reasoning, coding, instruction-following, and agent benchmarks.

## Gotchas & tricks

- **Index quality is everything**: a weak index misses relevant blocks even after residency bias, and the residency bias amplifies the miss. Use at least 2 layers' summaries, not just one.
- **Block size**: too small means a huge index and many fetches; too big means wasted RAM per fetch. Working range in Millie 2: ~512–2048 tokens per block.
- **Prefetch budget must respect storage bandwidth**: if the fetch queue exceeds what storage can deliver in the compute budget, the pipeline stalls. Cap the queue, drop low-score misses.
- **Residency bonus scale is per-task**: retrieval-heavy tasks benefit from a smaller bonus (fetch when needed); conversational tasks tolerate a larger bonus (locality dominates).
- **Combines with [expert-streaming](./expert-streaming.md)**: use the same residency-aware infra for both; KV blocks and expert weights share the storage controller.

## Sources

- Paper: *Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context* — Ben Krause — 2026 — [arXiv:2611.41874](https://arxiv.org/abs/2611.41874).
- Related: InfLLM, Quest, H2O (KV selection methods at server-scale).
