# Spancast
*Depth — a non-Transformer speculative-decoding draft matched to the token distribution of code.*

**TL;DR:** Speculative decoding bolts a fast draft model onto a slow target to cut decoder latency. Existing learned drafts are stateless Transformer blocks designed for single-step natural-language prediction, and retrieval drafts stop at exact substring copies — but coding agents emit long runs of predictable syntax and repeated identifiers broken by rare branch points, a very different distribution. Spancast replaces the Transformer draft with Grouped State Channel (stateful recurrence across tokens) + Null-Key Attention (skip the shared prefix with a zero-value key), and drafts whole spans in parallel with Masked Parallel Tree Decoding that expands likely branches in constant steps. Beats learned and retrieval baselines in acceptance length and inter-token latency across target models, zero-shot to unseen targets.

**Prereqs:** [_speculative-decoding](_speculative-decoding.md)
**Related:** [../pre-training/mtp.md](../pre-training/mtp.md)

---

## What it is

A drafter architecture purpose-built for speculative decoding of code. The draft's job is to cheaply propose tokens the target will verify in parallel; existing drafts are Transformer blocks trained to be mini-LMs, which is a poor fit for runs-and-rare-branches code distributions.

## How it works

1. **Grouped State Channel.** A stateful recurrence (not attention) tracks a compact per-channel state across tokens. For long predictable code runs, state propagates rather than re-attending to the whole context — much cheaper and well-matched to the "finish this identifier or syntax" regime.
2. **Null-Key Attention.** The shared prefix contributes to the target but not to the draft. Null-Key Attention uses a zero-value key to *skip* the prefix without re-encoding it, so the draft's work scales with the suffix only.
3. **Masked Parallel Tree Decoding.** At each step, the draft emits a short *span* in parallel (not a single token) and expands the most likely branches as a tree, pruning with masked attention. Rare branch points get a few candidates; predictable spans get a single thick draft.
4. **Target-agnostic training.** The draft is trained once and *transfers zero-shot* to unseen target models — i.e. it does not inherit the target's vocabulary tying.

## Why it matters

Coding agents are the heaviest users of speculative decoding and the ones whose output distribution least resembles natural language. A draft architecture built around that distribution, instead of a Transformer wrapped around it, lifts acceptance length and cuts inter-token latency on multiple targets at once. Zero-shot target transfer is production-friendly: one drafter can sit in front of a fleet of code models.

## Gotchas & tricks

- Null-Key Attention is specific to speculative decoding's "prefix is shared" structure — it is not a general attention variant.
- Tree width/depth are the main latency knobs; wider trees raise acceptance but burn verify-side compute. Target-side batch limits dominate the sweet spot.
- The Grouped State Channel is *stateful*; batching heterogeneous prompts at the drafter requires per-stream state separation, unlike a vanilla Transformer draft.

## Sources

- Paper: *Native Draft Architectures for Speculative Decoding in the Coding Era* — Su & Huang, 2026 — [arXiv:2612.05048](https://arxiv.org/abs/2612.05048)
- Code: https://github.com/Hoyant-Su/Spancast
- Project page: https://hoyant-su.github.io/Spancast/
