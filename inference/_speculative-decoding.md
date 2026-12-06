# Speculative decoding

*Taxonomy — ways to amortise a large model's token-by-token decode by predicting tokens ahead and verifying them in parallel.*

**TL;DR:** Every variant has the same shape: a cheap predictor proposes future tokens, the target model verifies many at once, and an exact acceptance rule guarantees the output distribution is unchanged. Variants differ in *what the drafter is* (separate model, heads on the target, retrieval, no drafter at all) and *what the verification grammar is* (linear span, tree, trajectory).

**Related taxonomies:** *(none yet)*
**Depth files covered here:** [speculative-decoding](speculative-decoding.md) · [specwam](specwam.md) · [spancast](spancast.md)

---

## The problem

Autoregressive decode is memory-bandwidth-bound: each sampled token pays a full target forward pass but uses only a fraction of GPU FLOPs. Batching helps throughput but not single-request latency. The target distribution must be preserved exactly — no quality–speed tradeoff.

## The shared pattern

```
propose future tokens → verify in parallel with the target → accept longest valid prefix → advance
```

The acceptance rule is a rejection-sampling test calibrated against the target's conditional distribution, so the output is distributionally identical to naive decoding.

## Variants

| Technique | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| [speculative-decoding](speculative-decoding.md) (vanilla) | Small separate drafter proposes K tokens | Drafter quality caps the speedup | General chat / long-form text |
| Medusa (no depth file yet) | Extra heads on target predict future tokens | Changes target; needs training | When retraining target is cheap |
| EAGLE (no depth file yet) | Draft in target's feature space | Smaller drafter, better alignment | Frontier chat models |
| Lookahead decoding (no depth file yet) | Target itself proposes n-grams via Jacobi iteration | No drafter model | Model-serving without extra weights |
| Retrieval drafting (no depth file yet) | Copy spans from a corpus or recent context | Cheap but brittle outside copy | Code, long-prefix workloads |
| [spancast](spancast.md) | Non-transformer drafter with null-key attention and parallel span expansion | Custom drafter architecture | Code generation agents |
| [specwam](specwam.md) | Draft-and-correct inside one teacher call for diffusion policies | Diffusion-specific | Robot world-action models |

## How to choose

- Default for chat: vanilla speculative decoding with a 1–2B distilled drafter, K ≈ 4–8.
- When a frontier target is used and retraining it is cheap: EAGLE or Medusa — the drafter sees target features directly, so acceptance rates climb.
- Code-heavy workloads: retrieval drafting (fast, simple) or Spancast (bigger upside, custom drafter).
- Diffusion policies and world action models: SpecWAM, which fuses drafting and verification in a single teacher call.

## Adjacent but distinct

- **Continuous batching** amortises *across requests*, not within one request. It composes with speculative decoding.
- **Quantisation** shrinks the target forward pass cost; it multiplies speculative decoding's win.
- **Prefix caching / prompt caching** amortises prefill, not decode — orthogonal.

## Sources

- *Fast Inference from Transformers via Speculative Decoding* — Leviathan et al., 2023.
- *Accelerating Large Language Model Decoding with Speculative Sampling* — Chen et al., 2023.
- *Medusa*, *EAGLE*, *Lookahead decoding* — 2024.
