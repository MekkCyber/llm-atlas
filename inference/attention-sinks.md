# Attention Sinks
*Depth — a pathology of softmax attention, and why removing the first token breaks long-context models.*

**TL;DR:** The softmax in attention is forced to allocate probability mass somewhere. When no key is a good match, models learn to dump it onto a small set of tokens near the sequence start — "sinks." These sinks are load-bearing: evict them during KV-cache eviction and the model degenerates (repetition loops, perplexity blowup). Keep them, and you can roll long windows cheaply.

**Prereqs:** [attention](../fundamentals/attention.md), [multi-head-attention](../architectures/multi-head-attention.md)
**Related:** [dca](../fundamentals/dca.md), [resink](resink.md)

---

## What it is

Softmax attention is probability-normalized: every token must send its `sum(attention) = 1` *somewhere*. During training, when a head has no meaningful match for the current query, the cheapest allocation is a near-zero-value "dummy" key. Transformers discover this and dedicate a handful of early-sequence tokens (often token 0, sometimes special `<bos>`) to act as those dummies — **attention sinks**.

Evicting sinks during streaming / long-context KV compression removes this escape valve and the softmax starts dumping mass onto *content* tokens, polluting the computation.

## How it works

For a query `q` at position `t` and KV entries `{(k_i, v_i)}`, the output is `sum_i softmax(q · k_i / √d)_i · v_i`. If `q` has no good content match, training pushes the softmax to concentrate on sink positions `S`:

- `k_s` for `s ∈ S` is driven to a large-norm "attractor" key.
- `v_s` is small, so the sink barely contributes to the output.
- Non-sink content keys get `softmax ≈ 0`, which is the desired behaviour.

Streaming-LLM's fix (Xiao et al., 2023) is **preserve ≥ 4 initial tokens in the KV cache under all eviction policies**. Variants:

- **Keep token 0 only** — often enough for 1-sink heads.
- **Keep k initial + rolling window** — the canonical streaming pattern.
- **Prepend a learned sink token** — fine-tune a dedicated `<sink>` so eviction can be uniform (no special-case first tokens).

## Why it matters

- **Long-context serving**: streaming dialogue agents evict old KV entries to bound memory. Without sink preservation, perplexity explodes in minutes.
- **Hybrid architectures** (attention + recurrence): sinks interact badly with recurrent state zero-initialization. See [resink](resink.md) for the hybrid-specific failure mode.
- **Interpretability clue**: sinks are evidence that softmax's probability constraint is a strong architectural prior — one of the few "artifacts" of the loss, not the data.

## Gotchas & tricks

- The number of sink tokens is architecture- and training-specific; 4 is a safe default for Llama-family, but some heads only need 1.
- Sliding-window attention *without* sinks degrades quickly (~500 tokens). With sinks it holds for millions.
- Fine-tuning with explicit `<sink>` tokens can concentrate sink mass and simplify eviction logic.
- Post-norm vs pre-norm shifts *where* sinks appear, but not whether they appear.
- Quantization that treats sink keys as outliers (e.g. keeping them in bf16) prevents a different failure mode.

## Sources

- Paper: *Efficient Streaming Language Models with Attention Sinks* — Xiao et al., 2023 — https://arxiv.org/abs/2309.17453
- Paper: *ReSink* (hybrid LLMs) — Lu et al., 2026 — https://arxiv.org/abs/2612.32186
