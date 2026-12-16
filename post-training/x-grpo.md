# X-GRPO (Cross-Modal GRPO)
*Depth — GRPO variant with positive-gated multiplicative credit between text-side and image-side advantages for MM-DiT training.*

**TL;DR:** Naive GRPO on a multimodal generator adds text-side and image-side advantages, which lets a strong signal in one modality mask a bad signal in the other. X-GRPO instead *multiplies* separately-normalized text and image advantages and gates on positivity: a rollout only earns positive credit when BOTH text quality AND image-regeneration fidelity exceed their group baselines. Introduced in UniFlux for unified understanding+generation on MM-DiT (Flux-style) models.

**Prereqs:** [grpo.md](grpo.md), [_rl.md](_rl.md), [../multimodal/README.md](../multimodal/README.md)
**Related:** [dpo.md](dpo.md), [ppo.md](ppo.md), [cot-reward-model.md](cot-reward-model.md)

---

## What it is

A cross-modal reinforcement objective for unified multimodal models (MM-DiT, Flux-style) that trains jointly on text reasoning quality and image regeneration fidelity. The modification over standard GRPO is the *credit assignment rule* between modalities.

## How it works

For each rollout `o` under prompt `q`:

- Compute **text-side advantage** `A_text(o)`: GRPO-style group-normalized advantage over the text component (reasoning quality, correctness).
- Compute **image-side advantage** `A_image(o)`: GRPO-style group-normalized advantage over the image-regeneration component (how faithfully the generated image matches the ground-truth target under a perceptual metric).

Standard sum-of-advantages gives `A(o) = A_text + A_image`. X-GRPO instead uses:

```
A_xgrpo(o) = A_text(o) · A_image(o) · 1[A_text(o) > 0 AND A_image(o) > 0]
```

Three properties follow:

- **Positive gating.** If either modality's advantage is negative, total credit is zero — the rollout doesn't earn positive gradient from one modality covering for the other.
- **Multiplicative scaling.** Credit scales with the *product* of advantages, so rollouts strong in both modalities get amplified, rollouts weak in either get suppressed.
- **Separate group normalization.** Each modality normalizes its advantage within its own group, so scale mismatches don't let one modality dominate the gradient.

Applied inside a block-wise discrete flow matching training setup that adapts a pretrained MM-DiT for long-range multimodal reasoning without losing its generation prior.

## Why it matters

Prior cross-modal RL on unified generators either averaged rewards (hiding modality-specific failures) or trained separate heads (losing joint-benefit). X-GRPO is the first clean rule that explicitly requires joint correctness — exactly the property unified understanding+generation benchmarks measure. In UniFlux's reported 11-benchmark sweep, leading results on multiple benchmarks among evaluated unified models trace directly to this credit rule, with long-coherent cross-modal reasoning preserved alongside strong image synthesis.

## Gotchas & tricks

- **Positive gating is lossy.** A rollout with `A_text > 0, A_image < 0` contributes zero gradient — strong reasoning on a slightly-off image is discarded. Appropriate for the paper's regime; may be too strict for tasks where one modality is primary.
- **Variance.** Multiplicative advantages have higher variance than sums. Pair with larger group sizes or moving-average advantage normalization.
- **Not DPO-compatible out of the box.** The positive-gating step requires explicit per-rollout advantages; preference-pair-only methods like DPO don't surface those separately.
- **Scale calibration between modalities.** Both advantages are *separately* normalized, which is what makes the multiplication meaningful. Skipping normalization makes one modality dominate the product.

## Sources

- Paper: *Flux Learns to Write* (UniFlux) — Prakash, Nguyen, Juvekar, et al. (Virginia Tech / UT Austin, inferred), 2026 — [arXiv:2612.06439](https://arxiv.org/abs/2612.06439)
- Related: *DeepSeekMath / GRPO* (Shao et al., 2024) — the base GRPO objective.
