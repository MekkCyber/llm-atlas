# Selective KV Refresh
*Depth — repair long-input misreads by recomputing K/V for the small subset of rows the reasoning actually re-mentions.*

**TL;DR:** Reasoning models prefill the input once and attend to it from a frozen KV cache. Add candidate facts to the prompt and multi-hop accuracy drops 10–24 points — length- and position-matched controls rule out raw prompt length, pointing to *number of weak distractors* as the cause. Native-style **selective KV refresh**, which recomputes K/V for just the ~0.23% of input rows the reasoning mentions mid-chain, repairs most misreads at near-zero overhead. Overwriting rows without replaying the reasoning suffix doesn't work, which pins down the mechanism.

**Prereqs:** [README.md](README.md), [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md) · [../safety/distractor-attack.md](../safety/distractor-attack.md)

---

## What it is

A decoding-time intervention for reasoning models with long inputs. Instead of letting the model attend to a stale KV cache for the whole chain of thought, selectively recompute K and V for the small subset of input rows the reasoning actively names, keeping the rest of the cache intact. The motivation is empirical: many weak distractors collectively dilute attention mass, and once attention has been drawn toward wrong rows at prefill, uniform sharpening cannot correct it — but conditioning K/V on the current reasoning suffix can.

## How it works

1. **Monitor the reasoning suffix.** During decoding, track which input tokens the model mentions (by surface match, entity link, or a cheap rerun of a span classifier). On a 4K-token input, this subset averages ~0.23%.
2. **Recompute K/V for the mentioned rows only.** Run those rows forward through the attention layers *with the reasoning suffix in context* — so the key/value projections reflect the current state, not the stale prefill. Overwrite just those rows in the cache.
3. **Continue decoding.** The next few reasoning steps attend to a cache that's mostly frozen but has freshly refreshed K/V for exactly the rows the model is reasoning about.

The authors show this repairs most of the multi-hop accuracy loss from added distractors. Two key ablations:

- **Overwrite without suffix replay.** Recompute K/V for the mentioned rows but *without* the reasoning suffix in context, then overwrite. Repairs very little — the refresh must be suffix-conditioned.
- **Uniform attention sharpening.** Scale attention logits toward the top-K rows. Doesn't help once distractors have already led — the problem isn't dullness, it's wrong focus.

## Why it matters

- **Isolates a specific inference-architecture cost.** "Prefill once, think long" is the default for reasoning models and has a measurable accuracy tax at scale.
- **Low-overhead fix.** 0.23% of rows means the refresh pass is cheap — far cheaper than growing the cache or re-prefilling.
- **Points at a native change.** The paper's framing is that external patching has a trigger-lag problem (you notice a misread only after the model commits) and a replay cost. Refreshing the cache *natively*, during decoding, is the suggested direction.
- **Benign cousin of distractor attacks.** The same mechanism (many weak distractors diluting attention) underlies existing distractor-based jailbreaks — see [../safety/distractor-attack.md](../safety/distractor-attack.md).

## Gotchas & tricks

- **Selection accuracy matters more than coverage.** Refreshing *wrong* rows (not actually re-mentioned) can shift attention away from correct ones. Surface-match is a safe start; learned span classifiers can help but add compute.
- **Only helps on long inputs with many distractors.** Short inputs or clean distractor-free inputs show little gain — the prefill cache was already fine.
- **Still prefill-once from the user's side.** The refresh is a serving-time trick; the user prompt is unchanged.
- **Does not help repeated hallucination.** If the model misreads an entity and the mistake is already in its reasoning suffix, refreshing input KV won't retract the written token — only reduce the chance of future rows being misread.
- **Effect reproduces on prose.** The paper reports the same patterns on Wikipedia and MuSiQue, not just synthetic benchmarks.

## Sources

- Paper: *Think Long, Read Once: Reasoning Models Still Pay for the Size of Their Input* — Fang, Fang, Li, 2026 — arXiv [2612.46915](https://arxiv.org/abs/2612.46915).
