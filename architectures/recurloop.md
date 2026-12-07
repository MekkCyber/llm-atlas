# Recurloop Transformer
*Depth — a weight-shared transformer that superposes computation along both depth and tokens.*

**TL;DR:** Recurloop reuses the same block weights along two orthogonal axes: *vertical* depth loops (iterate the shared layers inside a single token) and *horizontal* cross-token loops (pass each position's final state forward to the next token). Naive single-stream fusion of the two collapses: token identity and carried history compete for the same residual channels. Recurloop fixes this with gated RMS-rescaled feedback, asymmetric two-stream multiplexing, and a periodic multi-pass schedule — delivering up to 2.39× FLOP efficiency and 1.64–1.85× H100 wall-clock speedup at 113M–1.3B.

**Prereqs:** [transformer-block](transformer-block.md), [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../pre-training/mtp.md](../pre-training/mtp.md), [_normalization](_normalization.md)

---

## What it is

A compound weight-sharing recipe. Two existing lines — universal / looped transformers (depth loops) and recurrent carry (cross-token loops) — are known to each give modest wins at small scale, but combining them in one stack had failed because the shared block has to multiplex the current token's identity with the carried history on the same residual stream. Recurloop is the engineering fix that makes the combination pay off at ≥1B.

## How it works

1. **Two streams, not one.** The block maintains an *identity* path (the current token's signal) and a *history* path (the carried cross-token state) as separate residual streams. They cross through the shared layers via a learned multiplexer that is deliberately asymmetric: the history path feeds the identity path through a gated RMS-rescaled connection, but not the reverse.
2. **Depth loops with periodic multi-pass.** The shared layers iterate $k$ times per token. Every $p$ iterations, one unperturbed token pathway is preserved — the history path pauses so the identity path can refresh — which keeps fusion clean.
3. **Cross-token loops.** At the end of a token's processing, its final history state is passed to the next token's history stream. Full-prefix decoding with *Parallel KV caching* aligns inference with training and recovers most single-pass decode speed.

## Why it matters

A credible challenger to plain dense scaling at fixed parameter count. The paper reports monotone gains across 113M, 450M, and 1.3B, and the 1.3B model surpasses Qwen3.5-2B-Base on the ten-task mean and all four math and coding benchmarks — i.e. the FLOP efficiency wins compound with quality. Also notable: entity tracking and scratchpad-free code execution improve disproportionately, suggesting the carried-history pathway really does act like a working memory.

## Gotchas & tricks

- Single-stream naïve composition *underperforms* a plain Looped baseline — the two-stream multiplexer is not optional.
- Parallel KV caching at inference closes most of the gap to a vanilla transformer decoder (87–93% of single-pass decode speed) but requires the periodic multi-pass schedule to behave the same way at training and inference.
- Gains grow with repeated data; "2.39× FLOP efficiency" includes a modest data-repetition regime, while the fresh-data-only number is 2.0×.

## Sources

- Paper: *Recurloop Transformer: Superposition Across Depth and Tokens* — Feng et al., 2026 — [arXiv:2612.03907](https://arxiv.org/abs/2612.03907)
- Code: https://github.com/zgcagi/Recurloop
