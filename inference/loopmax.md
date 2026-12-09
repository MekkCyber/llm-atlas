# LoopMax
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Speculative decoding designed for **looped transformers** — architectures that apply the same transformer block repeatedly at depth. Instead of a separate draft model, LoopMax uses the target model at **shallow loop depth** as its own drafter and verifies several drafted blocks in a single **full-depth** pass, reusing the final-loop KV cache for alignment. Reported average 9.9× decoding speedup across three looped transformers and seven benchmarks, with mean acceptance length above 16 tokens.

**Prereqs:** [attention.md](../fundamentals/attention.md), [transformer-block.md](../architectures/transformer-block.md)
**Related:** [mla.md](../architectures/mla.md), [calkv.md](./calkv.md)

---

## What it is

Standard speculative decoding (vanilla spec, EAGLE, Medusa) needs an auxiliary **draft model** that is cheaper than the target. Training and serving two models is annoying, and the acceptance rate depends on how well the draft approximates the target.

**Looped transformers** apply the same transformer block $L$ times at depth to each token position — depth is a hyperparameter, not a cascade of distinct layers. LoopMax exploits this structure: a shallow pass through $k < L$ loops is already a cheap, aligned approximation of the full $L$-loop output of the *same* model. So the target is its own drafter — no auxiliary network, no training-time changes.

## How it works

Three moves make this fast:

1. **Self-draft at shallow depth.** For each decode step, run the target block for $k$ loops (e.g. $k = 2$ when $L = 8$) to draft multiple candidate tokens in parallel.
2. **Final-loop KV cache reuse.** The drafter reuses KV from the previous step's *final-loop* pass, keeping the drafter's context aligned with what the full-depth verifier would see.
3. **Block verification in one pass.** Instead of verifying one token at a time, LoopMax verifies a whole *block* of drafted tokens by running one full $L$-loop forward on the accepted prefix candidate. Rejection falls back to the last-accepted token.

Result: fewer verification passes per accepted token than token-by-token spec, because each full-depth pass clears a block.

## Why it matters

- Speculative decoding **without a second model**. No draft-model training, no distribution-mismatch tuning.
- Scales naturally with loop depth: the deeper the loop stack, the larger the speed gap between draft and verify — and the bigger LoopMax's win.
- Reopens looped / recurrent-depth architectures as practical inference candidates after they were held back by slow autoregressive decoding.

## Gotchas & tricks

- **Only applies to looped-depth architectures.** For a standard $L$-layer transformer with distinct per-layer weights, a shallow forward is *not* an approximation of the deep forward — the technique doesn't transfer.
- **Draft-depth $k$ is the main knob.** Too small: acceptance collapses (shallow draft diverges). Too large: draft cost approaches verify cost, speedup shrinks. Benchmark-dependent.
- **Final-loop KV reuse is load-bearing.** The paper's ablations credit much of the >16-token acceptance length to KV alignment; naive self-drafting without it underperforms.
- **Block-level verification wastes less than token-by-token** when acceptance is long, but costs the full pass on rejection. For low-acceptance workloads, token-level is still competitive.

## Sources

- Paper: *LoopMax: Aggressive Speculative Decoding for Looped Transformers* — Haiquan Lu, Zigeng Chen, Xinchao Wang, NUS, 2026 — [arXiv:2612.11533](https://arxiv.org/abs/2612.11533).
- Background: speculative decoding family (vanilla spec, EAGLE, Medusa) — covered in general inference-efficiency literature.
