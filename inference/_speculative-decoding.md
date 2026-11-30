# Speculative Decoding

*Taxonomy — accelerating autoregressive decoding by proposing multiple tokens (or actions) in parallel and verifying them against the target distribution.*

**TL;DR:** Autoregressive decode is latency-bound because each step is one forward pass per token. Speculative decoding runs a cheap *drafter* ahead of the target model, then verifies several drafted steps in **one parallel pass** of the target. Accepted drafts are kept, the first rejection falls back to the target's own sample. Expected speedup equals the average run length of accepted drafts, so the whole family lives or dies on drafter quality and acceptance geometry.

**Related taxonomies:** [_rl](../post-training/_rl.md) — unrelated but similarly uses "accept/reject"; here it's distributional.
**Depth files covered here:** [action-speculative-decoding](action-speculative-decoding.md)

---

## The problem

For LLMs, decode is memory-bandwidth-bound, not compute-bound: generating one token streams the whole weight matrix from HBM. A 70B model at FP16 reads ~140 GB per token — the GPU is ~5% utilized on compute. If you could *verify* K tokens in one forward pass (compute-bound), you'd get up to K× speedup for free, provided the drafts are mostly correct. The whole family is about building a drafter whose distribution matches the target closely enough that acceptance rates stay high.

For interactive video / world models the analogous bottleneck is the serial "wait-for-input → generate-frame" loop: idle GPU time between inputs is wasted. Action-level speculation (see [action-speculative-decoding](action-speculative-decoding.md)) reclaims it.

---

## The shared pattern

Every variant has the same three parts:

1. **Drafter** — proposes K candidate next tokens (or continuations) cheaply.
2. **Verifier** — the target model runs one parallel forward over all K drafts and returns their probabilities under the target distribution.
3. **Accept rule** — a rejection-sampling rule that preserves the target's exact distribution: accept drafted token $t_i$ with probability $\min(1, p_\text{target}(t_i) / p_\text{drafter}(t_i))$; on the first rejection, resample from the residual distribution.

The key invariant: **outputs are distributionally identical to naive decoding** from the target, regardless of drafter quality. Drafter quality only affects speed.

## Variants

| Technique | Drafter | Key idea | When it wins |
| --- | --- | --- | --- |
| Draft-and-verify (Leviathan '23, Chen '23) | Smaller target-family model | Standalone cheap LM generates K drafts | Draft model is ~10× cheaper and ~70% aligned |
| Medusa | Extra heads on target | Multiple prediction heads predict future tokens | No separate drafter to serve / co-host |
| EAGLE / EAGLE-2 | Feature-space draft head | Draft from last hidden state, not tokens | Higher acceptance from shared features |
| Lookahead decoding | N-gram cache from history | Reuse recent n-grams as drafts | Repetitive outputs (code, templates) |
| Self-speculative | Early-exit layers of target | Same model, fewer layers for drafts | Avoids any extra parameters |
| [action-speculative-decoding](action-speculative-decoding.md) | Branch per candidate action | Speculate video futures during idle time | Interactive world models |

## How to choose

- **Default for LLM serving:** EAGLE-family or Medusa — drafter lives inside the target, no separate serving stack.
- **Heterogeneous fleet already includes a small model** (e.g. 7B co-hosted with 70B): classic draft-and-verify is the simplest.
- **Repetitive / code-heavy generation:** lookahead decoding (zero training cost).
- **Interactive video / world models:** action-level speculation — the input stream has natural "idle" slots between user actions.

## Adjacent but distinct

- **Continuous batching / paged attention** — orthogonal; batches different requests. Stack speculative decoding on top for cumulative wins.
- **Quantization** — reduces per-step cost; speculative decoding reduces step count. Cumulative.
- **Non-autoregressive generation** — parallel decode without a verifier; loses the distributional guarantee.

## Sources

- Paper: *Fast Inference from Transformers via Speculative Decoding* — Leviathan, Kalman, Matias, 2023 — [arXiv:2211.17192](https://arxiv.org/abs/2211.17192).
- Paper: *Accelerating LLM Inference with Speculative Decoding* — Chen et al., 2023 — [arXiv:2302.01318](https://arxiv.org/abs/2302.01318).
- Paper: *Medusa* — Cai et al., 2024.
- Paper: *EAGLE / EAGLE-2* — Li et al., 2024.
