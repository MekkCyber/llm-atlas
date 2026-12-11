# Expert Routing Predictability
*Depth — empirical determinism curve of MoE expert routing + prefetch recipes.*

**TL;DR:** Across 16 MoE models, the *next* token's expert routing is ~90% predictable from past tokens, but predictability decays to ~18% at **64 tokens** out. A trained predictor recovers about half of the near-term signal; the rest depends on tokens not yet sampled. Using the predictor for expert prefetching saves **12–14%** of modelled decode time for a single user on a slow-interconnect link.

**Prereqs:** [_moe](./_moe.md)
**Related:** [deepseek-moe](./deepseek-moe.md), [aux-loss-free-balancing](./aux-loss-free-balancing.md)

---

## What it is

An empirical characterization of how *determined* a MoE model's future expert routing is by its past. Prior work assumed routing was either fully data-dependent (unpredictable, so prefetching is hopeless) or mostly cache-friendly (predictable, so just prefetch top-k and win). This paper measures the actual curve.

## How it works

Across 16 open MoE models (various sizes, training regimes):

1. **Measure routing predictability directly.** For each token position, record which experts were activated. Then compute, as a function of lookahead horizon `h`, what fraction of `h`-steps-ahead expert activations is determined by the first `t` tokens (measured as mutual information / top-k overlap).
2. **Train a predictor.** A small model takes the last K routing decisions + hidden state and predicts the next routing decision. Compare its accuracy to the measured predictability ceiling.
3. **Apply to caching.** Use the predictor as an expert-prefetching oracle in a disaggregated-expert serving simulation: load predicted experts from slow memory before they're needed.

### Headline curve

- Next-token routing: **~90%** predictable.
- 4-token horizon: still high but visibly decaying.
- **64-token horizon: ~18%** predictable — approaching random.
- Predictor accuracy: recovers roughly half of the near-term ceiling; the gap is tokens-not-yet-sampled uncertainty.

## Why it matters

- Makes expert-offload / disaggregated-expert serving a **measurable** design space instead of a hopeful heuristic.
- In the caching case study: **12–14%** modelled decode-time savings for a single user over a slow-interconnect link.
- Gives a quantitative bound on how deep an expert-prefetching lookahead is worth doing — past a few tokens, the win drops fast.

## Gotchas & tricks

- Predictability varies across models — fine-grained MoE with many small experts is *less* predictable at long horizons than coarse-grained MoE, because routing is more data-dependent.
- Looped-MoE (see `looped-lms.md`) further scrambles routing across passes; the paper's numbers are for non-looped MoE and likely over-state predictability for MiMiMo-style models.
- The 12–14% number is for **single-user slow-link** scenarios; batch serving with fast interconnect wins less.

## Sources

- Paper: *How Predictable Is Expert Routing in MoE Models?* — anonymized authors, 2026 — [arXiv:2612.13265](https://arxiv.org/abs/2612.13265)
