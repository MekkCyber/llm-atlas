# Attention Sinks
*Depth — the first-few-token "dumping grounds" that absorb unused softmax mass and keep attention well-behaved.*

**TL;DR:** Trained softmax attention almost always develops a few **sink tokens** — typically the first position(s) in the sequence — that attract a large fraction of each head's attention when no other token is a good match. Sinks exist because softmax has to sum to 1 but attention sometimes has nothing it wants to look at. Removing them (e.g. sliding-window attention that evicts position 0) silently breaks long-context quality. Streaming-LLM made this explicit; ReSink (2026) shows the mechanism also breaks in attention+SSM hybrids and proposes a fix.

**Prereqs:** [attention](../fundamentals/attention.md), [multi-head-attention](multi-head-attention.md)
**Related:** [transformer-block](transformer-block.md), [mla](mla.md)

---

## What it is

Softmax normalizes attention scores to sum to 1 per query. If a token has no good matches in the sequence, the softmax still outputs *some* distribution — the probability has to go *somewhere*. Trained models learn to send that excess mass to a stable "sink" location rather than smearing it across semantically relevant tokens. In practice this ends up being the first token (or sometimes the first few / the BOS token), which consistently receives disproportionate attention across heads and layers.

The sink is not a bug: it's the model's learned "no-op" target. Attention heads that don't need to retrieve anything on a given query still participate in softmax, and the sink absorbs them.

## How it works

The mechanism follows from the softmax identity. For a query with no strongly matching keys, raw dot-product scores are near-uniform and small. After softmax, mass gets spread across all keys — if the model wants an "off" switch for this head, it must find one key whose score reliably stays *high enough to dominate* the softmax when nothing else is active.

The earliest-position token is the only key every query has in common (every token attends to position 0 or BOS in causal attention). During training, a key direction that aligns strongly with "no-match queries" naturally crystallizes at position 0 — gradient descent concentrates the sink there because it's always available.

Consequences at inference:

1. **Window / streaming attention** that drops the initial tokens as the context slides *removes the sink*. Softmax then redistributes that mass across recent tokens, which look nothing like what the no-op sink looked like, and quality falls off a cliff.
2. **KV-cache compression** that evicts or heavily quantizes the first tokens hits the sink disproportionately. The sink's value vector is small, but its key must stay sharp enough to win softmax.
3. **Hybrid attention+SSM stacks** (per ReSink 2026): the recurrent state in the SSM layers carries information forward, overlapping with the role the attention sink plays. Naively combined, the sink's job shifts partway into the recurrent state and the attention softmax destabilizes. Explicitly re-establishing sinks inside the attention blocks of a hybrid fixes this.

## Why it matters

- **Explains "why does streaming LLM break the model."** Streaming-LLM's key finding is that *preserving* a few sink tokens, no matter how old, is enough to keep long-context quality intact under a sliding window.
- **Constrains KV-cache tricks.** Any scheme that compresses or quantizes the first tokens needs to preserve their keys at near-full precision.
- **Makes hybrid architecture design non-obvious.** Dropping attention layers into an SSM stack *looks* like adding capacity, but if sinks don't form properly the attention layers under-contribute. ReSink shows this is a mechanical, fixable issue — not a reason to avoid hybrids.

## Gotchas & tricks

- **A learned "dedicated sink token"** (prepend a trainable BOS-like token) works better than relying on position 0 to organically become one, especially for short contexts.
- **Sinks can be in multiple positions.** It's not always strictly position 0; some models settle on the first 3–4 tokens collectively.
- **Softmax1 / "attention off switches"** (a +1 in the softmax denominator, so mass can go to "nothing") removes the need for sinks structurally but requires training from scratch. Not a retrofit.
- **Don't confuse sinks with register tokens.** Vision-transformer "registers" (Darcet 2023) are analogous but trained end-to-end as extra learnable tokens; sinks are an *emergent* property of standard training.

## Sources

- Paper: *Efficient Streaming Language Models with Attention Sinks* — Xiao et al., 2023 — introduces the term and the "keep the first few tokens" fix.
- Paper: *ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLM* — 2026 — diagnoses sink degradation in attention+SSM hybrids and proposes a re-establishment fix.
- Paper: *Attention Is Off By One* — Miller, 2023 — softmax1 proposal.
- Paper: *Vision Transformers Need Registers* — Darcet et al., 2023 — the vision-side analog.
