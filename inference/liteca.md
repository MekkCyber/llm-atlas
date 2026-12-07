# LiteCa
*Depth — low-rank AdaLN feature caching that cuts DiT cache memory by 90–99% without retraining.*

**TL;DR:** Feature caching accelerates Diffusion Transformers by reusing intermediate module features across denoising timesteps. Forecasting-based caches (predict the feature instead of recomputing it) are quality-friendly but memory-hungry: module-level features and their histories balloon GPU memory. LiteCa observes that Adaptive Layer Normalization (AdaLN) modulation parameters are *low-rank*, so the cache can be stored in a compact low-rank form with an adjustable rank per memory budget. A plug-in Test-Time Correction step then recovers generation quality without changing the underlying forecasting method. Training-free, drop-in.

**Prereqs:** [../architectures/_normalization.md](../architectures/_normalization.md), [../architectures/transformer-block.md](../architectures/transformer-block.md)
**Related:** [_speculative-decoding](_speculative-decoding.md)

---

## What it is

A memory-efficient replacement for module-level feature caches in DiT serving. It targets the specific sub-tensor that dominates cache size — the AdaLN modulation parameters — and exploits their low-rank structure, rather than compressing the entire feature tensor uniformly.

## How it works

1. **Low-rank cache.** For each cached timestep, the AdaLN modulation parameters are decomposed into rank-$r$ factors. $r$ is a knob set per memory budget. Non-AdaLN cached tensors retain their usual shape.
2. **Forecasting layer.** Whatever temporal-extrapolation method the base scheme used (predicting module features across timesteps) operates on the low-rank factors instead of full-rank modulation.
3. **Test-Time Correction.** At inference, a small correction pass refines the forecasted feature using the current step's partial activations, closing the small quality gap that low-rank storage introduces. The underlying forecasting method is unchanged.

Nothing is trained; LiteCa slots into a running DiT serving stack.

## Why it matters

Diffusion-model serving is usually memory-bound before it is compute-bound. A 90–99% cut in feature-cache memory, with equal-or-better inference speed and generation quality, makes deeper DiT cache windows practical on commodity GPUs and composable with paged-attention-style serving.

## Gotchas & tricks

- The low-rank structure is specific to AdaLN; applying the same rank-$r$ compression uniformly to all module features loses more quality than it saves memory.
- Test-Time Correction is near-free compute but non-optional — without it, aggressive rank cuts visibly hurt sample quality.
- Pair with LRU-style cache eviction: the adjustable rank lets the operator trade quality for cache window depth, not just for peak memory.

## Sources

- Paper: *LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration* — Shan et al., 2026 — [arXiv:2612.06318](https://arxiv.org/abs/2612.06318)
- Code: https://github.com/samynhn/LiteCa
- Project page: https://samynhn.github.io/LiteCa/
