# KV Cache Eviction

*Depth — how serving systems pick which cached tokens to drop when the cache budget is smaller than the context, and why learned eviction beats heuristics in streaming modalities.*

**TL;DR:** For long or streaming contexts the KV cache outgrows the serving budget, so old tokens must be evicted. Classical policies are heuristic — attention-score top-$k$, recency windows, sink tokens — and tuned per model. Learned policies add a lightweight gate that is trained jointly with the backbone under a **fixed cache budget**; at inference the gate combines with standard attention / recency terms. DuplexKV, for full-duplex speech LLMs, goes further: **Judged Eviction Tuning (JET)** fine-tunes the gate against an LLM judge's verdict on complete replies, not on per-token proxies. Result on Full-Duplex-Bench (user-interruption task): best judge score on both MiniCPM-o 4.5 and Raon-SpeechChat backbones, with the lead growing in longer conversations.

**Prereqs:** [README.md](./README.md)
**Related:** [../architectures/mla.md](../architectures/mla.md) · [../multimodal/README.md](../multimodal/README.md)

---

## What it is

A KV cache holds every past token's key and value vectors so attention at the current step runs over the whole context in $O(\text{context})$. Once the context exceeds the budget (memory, latency), some keys and values must go. The eviction policy chooses which.

Common classical policies:
- **Attention top-$k$** — keep the tokens most recently attended to.
- **Recency window** — keep the last $w$ tokens.
- **Sink tokens** — always keep the first few positions (they absorb disproportionate attention in decoder-only models).
- **Combinations** of the above.

These are heuristic and generally tuned per model and per task.

## How it works

A learned eviction policy like DuplexKV adds a **gate**: a small head that, at every step, predicts a keep/drop score per cached token given current state. Training:

1. Fix the cache budget.
2. Sample long-context rollouts.
3. Backprop the downstream loss through the gate's soft decisions (straight-through or Gumbel).

At inference the gate's score is combined with attention and recency terms so the policy stays compatible with fast-path attention kernels.

**Judged Eviction Tuning (JET).** A second phase: after the gate is trained, fine-tune it against an **LLM judge** that scores complete generated replies (not individual tokens). This aligns the eviction objective with what the serving system actually cares about — coherent replies in long conversations — rather than a per-token proxy loss that can drift.

## Why it matters

- **Streaming modalities are the hard case.** Text LLMs can often get away with recency + sinks. Full-duplex speech, long-video, and continuous computer-use contexts cannot — the "interrupt me then remember what we were doing" pattern breaks naive eviction.
- **Reply-level supervision matches the serving objective.** JET is the first large-scale application of judge-level tuning to eviction; the lead over heuristic policies grows with conversation length, exactly where heuristics fail.
- **Compatible with existing kernels.** The gate is a small head; it does not change the attention primitive.

## Gotchas & tricks

- Learned gates shift the eviction distribution — expect to recompute offline-quality metrics for your model once you swap policies.
- JET requires a **judge** you trust at reply granularity. If the judge is biased, the gate inherits it.
- The budget must be *fixed during training* — training at one budget and serving at another partially voids the gains.
- For decoder-only text LLMs, sink tokens remain cheap and surprisingly strong; learned gates shine most on streaming multimodal models.

## Sources

- Paper: *DuplexKV: Understanding and Learning KV Cache Eviction in Full-Duplex Speech Models* — Choi, Kim, Roh, Lee — Kakao / KAIST AI, 2026 — [arXiv:2612.29415](https://arxiv.org/abs/2612.29415)
