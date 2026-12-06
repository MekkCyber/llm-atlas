# Spancast — Native Draft Architectures for Code Speculative Decoding
*Depth — a non-transformer draft model tailored to code's bursty, long-boilerplate distribution.*

**TL;DR:** AI coding agents spend most of their decode time on long, mostly-predictable code bursts, so speculative decoding has the largest upside exactly there. Existing drafters either reuse a transformer block designed for single-token text prediction or copy literal substrings from retrieval. Spancast introduces a bespoke drafter: a **stateful recurrent channel**, a **null-key attention** trick that lets the drafter skip the prefix on novel tokens, and **parallel span drafting** that expands likely branches in a constant number of steps. Reports longer accepted draft lengths than learned and retrieval baselines, lower inter-token latency across targets, and zero-shot transfer to unseen target models.

**Prereqs:** [speculative-decoding](speculative-decoding.md), [attention](../fundamentals/attention.md)
**Related:** [_speculative-decoding](_speculative-decoding.md), [specwam](specwam.md)

---

## What it is

A drafter architecture co-designed with code's generation pattern. Two observations shape the design:

1. Code generation is a sequence of **long boilerplate runs** (imports, type stubs, repeated structure) punctuated by short, high-entropy novel tokens.
2. On the novel tokens, the prefix is a weak predictor — the drafter should ignore it and lean on recurrence.

## How it works

Spancast replaces the transformer drafter block with three pieces:

- **Stateful recurrent channel.** A Mamba-style hidden state that carries boilerplate structure across spans without re-running attention over the whole prefix.
- **Null-key attention.** A learned "skip prefix" token in the attention keys; when its score dominates, the drafter effectively generates from state alone, bypassing the prefix KV. Keeps boilerplate runs cheap and novel tokens unbiased by stale context.
- **Parallel span drafting.** Instead of one-token-at-a-time autoregressive drafting, Spancast proposes a whole span of tokens in one pass, then expands a small number of likely branches in constant depth — pruning after the target's batched verify.

The target model verifies the entire drafted span (and the branch heads) in one forward pass, the usual speculative-decoding verification path.

## Why it matters

- Transformer drafters are optimised for English text; code shifts the distribution enough that a bespoke drafter clearly wins.
- Lower inter-token latency is what agentic coding workflows actually bottleneck on — multi-step tool loops are serialised by decode latency.
- **Zero-shot transfer to unseen targets** is the practical payload: one drafter can be deployed in front of many target models without retraining, unlike target-coupled drafters (Medusa, EAGLE).

## Gotchas & tricks

- Null-key attention has to be trained from scratch — glueing it onto a pretrained transformer drafter does not work.
- Parallel span drafting trades depth of search for width; it is not a replacement for tree-structured drafting on general text, where branching depth matters more than width.
- Acceptance rate on prose or chat outside code drops sharply — this is a coding-specific drafter.
- Retrieval drafters still beat Spancast on exact-copy workloads (duplicating a known snippet). The paper's claim is longer accepted length on *novel* code, where retrieval is weakest.

## Sources

- Paper: *Native Draft Architectures for Speculative Decoding in the Coding Era* — Haoyang Su, Weiran Huang — Fudan University; Shanghai Innovation Institute; Shanghai Jiao Tong University — arXiv 2612.05048.
