# CalKV
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A learned **compensation head** for KV-cache compression methods (RazorAttention, CAKE, KVzip) that keep a subset of past tokens and discard the rest. CalKV adds two small networks that correct the discarded tokens' **mean key and value** in each compressed layer. The paper's core finding: most of the gain comes from repairing a **systematic distributional shift** that doesn't depend on the discarded content — swapping in another document's statistics still keeps 82–92% of the benefit.

**Prereqs:** [attention.md](../fundamentals/attention.md), [mla.md](../architectures/mla.md)
**Related:** [multi-head-attention.md](../architectures/multi-head-attention.md), [loopmax.md](./loopmax.md)

---

## What it is

KV-cache compressors for long-context decoding keep a chosen subset $S$ of past tokens and drop the rest. The dropped tokens still carried signal, so recent methods tack on a small **learned compensation** that nudges attention outputs toward the uncompressed answer. CalKV is one such compensation — two small networks that predict the mean K and V of the discarded tokens from the retained ones — plus an analysis of *what* that learning is really doing.

## How it works

For each compressed layer:

1. **Base compressor** keeps $S$ tokens, drops the rest (RazorAttention / CAKE / KVzip style).
2. **CalKV heads.** Two small MLPs take the retained keys/values as input and predict $\bar{K}_{\text{drop}}, \bar{V}_{\text{drop}}$ — the means over the discarded set. These predicted means are injected into the attention computation as a pseudo-token with an appropriate attention weight.
3. **Joint calibration.** All compressed layers are trained **together** against the full (uncompressed) model's next-token predictions — not layer-by-layer. The paper shows layer-independent training recovers much less of the gap.

To diagnose what calibration learns, the paper evaluates CalKV with the **wrong document's** mean statistics plugged in. Performance stays within 82–92% of the correct-document setting — so the learning is mostly fixing a **systematic shift** that is document-independent, not the actual content of the dropped tokens.

## Why it matters

- **Decomposes KV compression into two problems.** A large, document-independent "systematic shift" that a tiny static patch could in principle fix, and a smaller document-dependent residual where real learning still helps.
- **Concrete numbers.** On Qwen3-8B at 25% cache budget: CalKV reduces loss on long-context-dependent tokens for RazorAttention, improves RULER for RazorAttention and CAKE, and improves KVzip. Transfers to Llama-3.1-8B and Llama-3.2-1B with retraining.
- **Shifts research direction.** Future compensation work should separate systematic-shift correction (cheap, static) from content-dependent repair (small, learned).

## Gotchas & tricks

- **Joint calibration is non-negotiable.** Training one layer at a time against the full model is much weaker — compounding errors across layers aren't repaired.
- **Still needs retraining per base compressor.** CalKV weights trained for RazorAttention don't plug into CAKE unchanged — the retained-token distribution differs.
- **Doesn't fix low-cache-budget cliff.** Compression ratios below ~20% hurt all methods in a way CalKV can't recover: the retained set is too sparse for even the systematic-shift correction.

## Sources

- Paper: *What Learned KV-Cache Compensation Actually Repairs* — Satyam Rai, 2026 — [arXiv:2612.11620](https://arxiv.org/abs/2612.11620).
- Related compressors: RazorAttention, CAKE, KVzip — background in the long-context inference literature.
