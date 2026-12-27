# ReSink
*Depth — training-free fix for attention-sink collapse in hybrid attention+recurrence LLMs.*

**TL;DR:** Hybrid LLMs (fixed-size recurrent state alongside softmax attention) collapse into repetition loops when old KV entries are evicted, even though a pure-attention model stays stable. ReSink traces the failure to zero-initialized recurrent state leaking a non-zero "sink" value into attention, and fixes it by evaluating boundary tokens against a zero linear state while forwarding the real prefix state to later tokens. Adds <0.7% latency, no retraining.

**Prereqs:** [attention-sinks](attention-sinks.md), [multi-head-attention](../architectures/multi-head-attention.md)
**Related:** [dca](../fundamentals/dca.md)

---

## What it is

Hybrid architectures (Jamba, Griffin, Mamba-2 hybrid, …) alternate softmax-attention layers with fixed-size recurrence (linear attention / SSM). For long-context serving, they evict KV entries from the attention layers while keeping the recurrent state. ReSink is a **training-free rule** for how the recurrent state is passed at the boundary of the kept window so attention sinks continue to work.

## How it works

The failure mode: at the eviction boundary, the recurrent state is zero-initialized (as at sequence start). A zero linear state maps the boundary token's query to a shared "sink" key — but with a **non-zero value** — because the recurrence hasn't accumulated any signal yet. That non-zero value dominates post-eviction attention and drags generation into a loop.

ReSink's rule, applied at the kept-window boundary only:

1. **For the boundary token**: compute its attention from a **zero linear state** (so the sink is clean, with zero value — this matches pure-attention behaviour).
2. **For every subsequent token in the kept window**: forward the real prefix state, as usual.

Two states are tracked across the eviction boundary (zero + real), but only for one token — the cost is a single extra recurrence step. No new KV slots, no special sink tokens, no retraining.

## Why it matters

- Hybrid LLMs are the main efficiency alternative to pure transformers for long-context serving. The attention-sink pathology in hybrids is more destructive than in pure attention (loops, not just higher ppl).
- Being *training-free* and compatible with vLLM / SGLang out of the box makes it immediately deployable.
- Clarifies that attention sinks aren't just "keep the first few KV entries" — they're a joint property of key, value, *and* any recurrent state feeding the attention layer.

## Gotchas & tricks

- Applies at every eviction boundary, not only at sequence start.
- The extra recurrence step is cheap but must land in the right order; naive async implementations can skip it.
- Reported to hold perplexity flat and generation loop-free out to 1M tokens on the authors' models.

## Sources

- Paper: *ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLM* — Mingfei Lu, Xixuan Hao, Zinuo Li, Xichong Zhang, Zhuo Cai, 2026 — https://arxiv.org/abs/2612.32186
