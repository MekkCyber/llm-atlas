# Recurrent Depth (ReDAPT)

*Depth — converting a trained Transformer into a looped model that reuses its middle layers at inference.*

**TL;DR:** Recurrent depth adaptation turns a post-trained Transformer into a *looped* model: at inference, the forward pass passes through a contiguous block of middle layers **three times** (or N times) instead of once. The parameter count stays the same; only compute grows. Two training stages make this work: supervised fine-tuning teaches the model to tolerate and benefit from the extra depth, then on-policy distillation polishes the reasoning. On six models in the Qwen3 / OLMo 3 / Ministral 3 families, looping gains **+13 pts on competition math and +19 pts on code generation** over the un-looped baseline trained the same way. An orthogonal scaling axis to "more CoT tokens".

**Prereqs:** [../fine-tuning/README.md](../fine-tuning/README.md), [long-cot-rl.md](long-cot-rl.md), [../on-policy-distillation.md](../on-policy-distillation.md)
**Related:** [../../architectures/transformer-block.md](../../architectures/transformer-block.md) · [../_post-training.md](../_post-training.md)

---

## What it is

A post-training technique that modifies a *trained* model's inference pass without adding parameters:

- Pick a contiguous block of middle layers $[L_a, L_b]$.
- At inference, pass through the block multiple times (3× in ReDAPT, configurable) before continuing to the top layers.
- Train the model to use this structure effectively.

Not to be confused with:
- **Depth-wise scaling at pretraining time** (stacking more unique layers) — adds parameters.
- **Universal Transformers / recurrent layers** (loop over a *single* shared layer) — a different architectural choice from the start.
- **Test-time compute scaling via more tokens** (chain-of-thought) — spends compute on tokens; recurrent depth spends compute on layers.

The ReDAPT recipe shows recurrent depth is *trainable from a post-trained checkpoint*, not just from-scratch architecture work.

## How it works

Two stages after the base model is already post-trained:

### Stage 1 — SFT to use the depth

Fine-tune the model with the looped inference pattern already active, on a mix of its existing SFT data. The model learns to:

- Not drift catastrophically after the first pass (naive looping of an un-adapted model wrecks the output).
- Treat each pass as a *refinement step* — later passes focus on different aspects of the token being predicted.
- Keep its residual stream numerically stable across passes.

Without this stage, direct looping of a trained model produces nonsense: the residual stream gets passed through the same weights multiple times with no guarantee of stability, and the output distribution collapses or explodes.

### Stage 2 — On-policy distillation

Distill the model's own best rollouts into the looped model, on-policy. This acts as a reasoning-specific polish:

- The looped model generates candidate solutions.
- Verified or teacher-graded trajectories are used as targets.
- Per-token supervision refines the model's use of the extra depth.

The on-policy nature matters because the model is now sampling from a *different* distribution than its pre-looping self, so offline distillation targets drift.

### Choice of $[L_a, L_b]$ and loop count

ReDAPT picks a middle-layer block (the specific range is model-family-dependent) and a 3× loop count. The authors do not claim these are universally optimal; they report them as the configuration that gave consistent gains across six base models.

## Why it matters

**Another axis for test-time compute.** The dominant story for 2025 has been "scale inference by generating more CoT tokens." Recurrent depth is a second axis: spend *the same tokens* through more compute per token. These compose:

- Long-CoT RL ↑ tokens per answer.
- Recurrent depth ↑ compute per token.

**Cheap to deploy.** No new parameters. Serving infrastructure can treat the looped pass as a modified attention schedule. Memory footprint unchanged (same weights, same KV cache per token).

**Base-model agnostic.** Confirmed on Qwen3, OLMo 3, and Ministral 3 families, with consistent double-digit gains on math and code — strong evidence it is not a per-family trick.

**Clarifies what reasoning is.** If +19 code-gen points come from looping existing layers, much of what we call "reasoning" may be *deep refinement of the current token* rather than *long serial computation across tokens*. This has implications for how we think about reasoning benchmarks and what "chain-of-thought" is actually doing.

## Gotchas & tricks

- **Can't skip stage 1.** Direct inference-time looping on a vanilla post-trained model degrades sharply. The SFT stage is non-negotiable.
- **Loop count ≠ free compute.** Latency grows roughly linearly with the loop count on the looped block. 3× loops cost about 2× total compute (top and embedding layers aren't looped). Pick based on your latency budget.
- **Middle-layer choice matters.** Looping the top layers damages output quality; looping very early layers damages encoding. The sweet spot is middle-block and family-specific.
- **Doesn't improve everything.** The paper reports headline gains on math and code (tasks with clear reward signal). Less clear on open-ended generation.
- **Interacts with KV cache and speculative decoding.** The looped pass changes the shape of attention schedules; speculative-decoding recipes need to be aware that the target does N passes over the same layers.

## Sources

- Paper: *ReDAPT: Recurrent Depth Adaptation for Large Reasoning Models* — Han, Cai, et al., 2026 — [arXiv:2612.44397](https://arxiv.org/abs/2612.44397)
- Related: *Universal Transformers* — Dehghani et al., 2018 — from-scratch looped architecture.
- Related: *DeepSeek-R1* distillation experiments — companion test-time-compute axis (more tokens).
