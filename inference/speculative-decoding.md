# Speculative decoding
*Depth — amortise a large model's token-by-token decode by having a cheap drafter propose spans and letting the target model verify them in parallel.*

**TL;DR:** A small, fast **draft model** proposes K candidate tokens; the large **target model** verifies all K in one forward pass by scoring their logits in parallel. Accepted tokens cost ~1 target forward for K, instead of K. The acceptance rule is exact — speculative decoding provably samples from the target distribution — so correctness is free; the only cost is a mis-prediction penalty on rejected spans. The main engineering lever is the drafter architecture and the span length K.

**Prereqs:** [attention](../fundamentals/attention.md)
**Related:** [_speculative-decoding](_speculative-decoding.md), [specwam](specwam.md), [spancast](spancast.md)

---

## What it is

In autoregressive decode each sampled token is a full forward pass through the target model `M`. Throughput is memory-bandwidth-bound, so most GPU FLOPs sit idle. Speculative decoding (Leviathan 2023, Chen 2023) fills them.

Each decoding step:

```
1. drafter D proposes K tokens        d_1 ... d_K  (K ~ 4..16)
2. target M scores all K in parallel  -> K+1 logit distributions
3. accept the longest prefix d_1..d_t that passes the acceptance test
4. sample one bonus token from M's logits at position t+1
5. advance by t+1 tokens; repeat
```

The acceptance test for position *i* is a rejection-sampling check that preserves M's exact distribution: accept with probability `min(1, M(d_i | ctx) / D(d_i | ctx))`. This is exact — the output is distributionally identical to naive decoding from M.

## How it works

The speedup is `E[t+1] × forward_cost(M) / (forward_cost(M) + K × forward_cost(D))`. Three knobs:

- **Drafter quality.** The closer `D`'s conditionals are to `M`'s, the higher the acceptance rate. A tiny LM distilled from M, a quantised M itself, Medusa heads glued on top of M, or an EAGLE-style feature-space drafter.
- **Span length K.** Longer spans trade more acceptance-loss risk for better amortisation. Dynamic K (keep drafting while acceptance stays high) wins over fixed K.
- **Verification kernel.** The target model must consume K candidates in one attention call with a mask that scores them independently.

Variants extend one of these three axes. EAGLE and Medusa swap the drafter for cheaper feature-level heads. Lookahead decoding uses the target itself to generate n-grams. Tree-structured drafts propose a branching candidate tree, verified in a single attention pass.

## Why it matters

- **Latency without retraining the target.** Drop-in; no change to M's weights or distribution.
- **Scales with decode-boundedness.** Benefits are largest in long-form generation (chat, code, reasoning), smallest in prefill-heavy workloads.
- **Composes with batching and quantisation.** Continuous batching can speculate for some sequences and plain-decode for others; INT4 or FP8 target weights multiply the win.

## Gotchas & tricks

- **Drafter-target vocabulary mismatch** breaks acceptance. Share the tokenizer or project between vocabularies.
- **Acceptance rate collapses on long tails.** OOD prompts (code with rare identifiers, non-English spans) see 2–3× worse speedup than in-distribution chat.
- **Batched speculative decoding needs variable-length verification.** Different sequences accept different spans; the scheduler must re-pack after each step.
- **Correctness depends on matched sampling temperatures.** Draft at the target's effective temperature; otherwise rejection rates spike.
- **For diffusion / multi-step inference** the same idea works but the "target distribution" is a denoising trajectory, not a next-token distribution — see [specwam](specwam.md) for the draft-and-correct variant.

## Sources

- Paper: *Fast Inference from Transformers via Speculative Decoding* — Leviathan et al., Google, 2023.
- Paper: *Accelerating Large Language Model Decoding with Speculative Sampling* — Chen et al., DeepMind, 2023.
- Paper: *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads* — Cai et al., 2024.
- Paper: *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty* — Li et al., 2024.
