# Decide-then-Render (DtR)

*Depth — training-free few-step sampler for flow models that decides composition at low resolution, then renders at full resolution with the seed's original noise.*

**TL;DR:** Few-step samplers for large text-to-image flow models often drift away from the 50-step reference even at the same seed — subjects, attributes, layout change. **DtR** observes that **coarse structure is set early** (while noise is still high) and uses a two-stage recipe: a few **low-resolution** steps to settle composition, then **rebuild the full-resolution state using the seed's original noise**, then render details at full res. Training-free. **11–25× faster than the 50-step reference** across four large models with closer-to-reference outputs; transfers to a held-out model and to video.

**Prereqs:** [../architectures/README](../architectures/README.md)
**Related:** *(none)*

---

## What it is

A sampler for diffusion / flow-matching models that reduces step count while preserving **seed faithfulness** — same seed → same picture, under the fast sampler as under the reference.

Prior few-step samplers (DPM++, consistency distillation, LCM, SD3-Turbo) compress the trajectory but often diverge from the slow reference even at the same seed. DtR's framing is that these methods are bottlenecked by the fact that composition and detail are decided at the same resolution and the same noise level; separating them is cheaper.

## How it works

### The two stages

```
stage 1 — decide:
  run K low-resolution steps starting from noise z_T
  → latent z_mid at low res carries the picture's composition

stage 2 — rebuild + render:
  upsample z_mid to full resolution
  re-inject the seed's original noise at the appropriate noise level
  → z_mid_full at full resolution, seed-noise preserved
  run the remaining steps at full res to render details
```

Two conceptual moves:

1. **Low-res composition.** Early steps (high noise) set which objects go where. Doing them at low resolution costs a fraction of the full-res step budget and does not perceptibly change what gets decided.
2. **Seed-faithful rebuild.** The transition from low-res to full-res is the delicate part. DtR's reconstruction uses the *seed's original noise at the current noise level*, not a resampled or interpolated noise. This is what preserves seed → picture consistency; naive upsample-then-render drifts.

### Training-free

No new weights, no distilled student. DtR is a scheduling + state-reconstruction wrapper around an existing sampler. You can drop it onto a Flux/SD3/Stable Diffusion flow model by rewriting the sampler loop.

### Transfer

Paper reports that the same scheduling transfers to:

- A **held-out** model the authors did not tune on — the recipe is model-generic.
- **Video** flow models — the composition-before-detail decomposition applies to temporal generation.

## Why it matters

- **Seed-faithful few-step sampling.** The previous ceiling for 4–8 step samplers was visible identity drift; DtR closes it without training.
- **11–25× speed over the 50-step reference** at closer-to-reference outputs than the comparable few-step samplers on the same budget.
- **Training-free generalizes.** Consistency-distilled or SDS-style students need a new training pass per base model; DtR reuses the pretrained flow.
- **Explains a phenomenon worth citing.** "Coarse structure is set early" is a clean, falsifiable framing that will shape downstream sampler design.

## Gotchas & tricks

- **Low-res step count matters.** Too few and composition is noisy; too many and the speed advantage shrinks. The paper reports a small sweet spot per model.
- **Upsample scheme is part of the method.** A bad upsampler (nearest-neighbor, naive bicubic) leaks aliasing into the full-res render. The paper's rebuild step is noise-aware, not pixel-aware.
- **Seed's original noise is essential.** Re-sampling noise instead of reusing the seed's trajectory breaks seed faithfulness and is the common failure of naive two-stage sampling.
- **Doesn't help with diversity.** DtR tightens the sampler to the slow reference; if you wanted exploration, stick with the full sampler or crank the guidance.
- **Not a replacement for distillation.** For sub-4-step sampling, consistency-distilled students still win. DtR is the sweet spot for 6–12 steps with seed faithfulness.
- **Video transfer is preliminary.** The paper demonstrates transfer qualitatively; production video work has its own motion-consistency failure modes DtR does not address.

## Sources

- Paper: *Same Seed, Different Picture? Deciding Early at Low Resolution for Seed-Faithful Few-Step Flow Sampling* — Duan, Feng, Li, Tian, 2026 — arXiv:2611.30728. Introduces DtR, the two-stage schedule, and the transfer-to-video result.
