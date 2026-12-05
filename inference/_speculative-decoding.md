# Speculative decoding

*Taxonomy — accelerate autoregressive generation by proposing multiple tokens cheaply and verifying them in a single batched forward pass.*

**TL;DR:** A small, fast **drafter** proposes $k$ tokens ahead; the big **target** model verifies all $k$ in one forward pass by comparing their probabilities to its own. Accepted tokens cost one target forward for many tokens of output, so end-to-end latency drops 2–3×. Variants differ in how the drafter is built (separate small model, self-draft heads, retrieval, native recurrent) and in how verification is structured (chain, tree, draft-and-correct for diffusion).

**Related taxonomies:** [_rl](../post-training/_rl.md) (unrelated technique, but both "amortize an expensive computation with cheaper proposals")
**Depth files covered here:** [speculative-decoding](speculative-decoding.md) · [spancast-drafter](spancast-drafter.md) · [diffusion-speculative-decoding](diffusion-speculative-decoding.md)

---

## The problem

Autoregressive decoding is sequential: each new token requires one full target-model forward pass. For a 70B-parameter LLM, that's a ~20ms–50ms per-token floor on any GPU — not a compute limit but a **memory-bandwidth** one, since every step loads all weights to produce one scalar per layer.

The core observation: most steps are easy. Common continuations ("the", " of", `\n`) or predictable code spans can be guessed by a far smaller model. If we can *guess* $k$ tokens cheaply and *verify* them in a single batched target forward, we trade sequential forwards for parallel verification.

## The shared pattern

1. **Draft.** A cheap drafter produces $k$ candidate tokens.
2. **Verify.** Run the target on the draft with KV cache extended by $k$; compute its token probabilities in one batched call.
3. **Accept.** For each drafted token $i$, accept with probability $\min(1, p_{\text{target}}(t_i) / p_{\text{draft}}(t_i))$. Reject on first failure; sample the rejected position from the corrected target distribution; discard the rest of the draft.

This gives an **unbiased sample** from the target distribution — same quality, just faster. Average accepted span is 1–8 tokens depending on drafter quality.

## Variants

| Technique | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| [speculative-decoding](speculative-decoding.md) | Chain draft from a smaller same-family model | Needs a trained drafter | General LLM inference with any paired model |
| EAGLE / Medusa (no depth file yet) | Self-draft heads on the target itself | Tied to one target model | High-throughput serving of a fixed target |
| Retrieval drafter (no depth file yet) | Pull next tokens from a corpus index | Weak outside in-distribution text | Code completion, boilerplate |
| [spancast-drafter](spancast-drafter.md) | Non-transformer stateful drafter + prefix-skip attention | Needs training; coding-biased | Coding agents, long predictable spans |
| [diffusion-speculative-decoding](diffusion-speculative-decoding.md) | Draft-and-correct for diffusion action models | Verification is a denoising step, not a logit comparison | Robot WAMs, few-step diffusion control |

## How to choose

The **modern default for a single large LLM**: use EAGLE-style self-draft heads when you own the target and can retrain, or a small same-family drafter (7B drafting a 70B of the same lineage) when you don't. Retrieval drafters add almost nothing on free-form chat but can be stacked with a learned drafter for code. Spancast is the current frontier for coding-agent workloads. For diffusion action models (robot control), the chain-based LLM recipe doesn't apply — use draft-and-correct instead.

## Adjacent but distinct

- [MTP (multi-token prediction)](../pre-training/mtp.md) — a training technique where the model natively predicts $k$ tokens ahead; the resulting model can *serve as its own drafter* but MTP alone is a pretraining objective, not a decoding scheme.
- [partial-rollouts](../systems/partial-rollouts.md) — a training/rollout efficiency trick, not an inference acceleration.

## Sources

- Paper: *Fast Inference from Transformers via Speculative Decoding* — Leviathan et al., 2023 — the chain-based original.
- Paper: *Accelerating Large Language Model Decoding with Speculative Sampling* — Chen et al., 2023 — the parallel DeepMind formulation.
- Papers: EAGLE (Li et al., 2024), Medusa (Cai et al., 2024), Spancast (2026, see depth), SpecWAM (2026, see depth).
