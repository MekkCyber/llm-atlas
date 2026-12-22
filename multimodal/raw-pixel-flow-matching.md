# Raw-Pixel Flow Matching
*Depth — unified multimodal generation and understanding directly on raw pixels, with no external vision codec at inference.*

**TL;DR:** Most unified multimodal models operate in a latent image space produced by a separately-trained visual tokenizer (VQ-VAE, continuous autoencoder). PITA (USTC / NUS / HKUST(GZ), 2026) trains a flow-matching model **directly on raw pixels** and uses two vision teachers only during training to distill semantic and geometric features into a middle layer. No external visual encoder or decoder is invoked at inference. The design matches or beats baselines on text-to-image at **~half** the sampling cost, leads non-LLM unified models on most VQA benchmarks, and unlocks **pixel-exact local editing**, **spatial planning**, and **zero-shot resolution / aspect-ratio extrapolation**.

**Prereqs:** [README](README.md)
**Related:** [../pre-training/README](../pre-training/README.md), [../post-training/rankgpo.md](../post-training/rankgpo.md)

---

## What it is

A single flow-matching generative model whose state space is the raw pixel grid:

- Input: text tokens and/or image pixels.
- Objective: flow matching (predicting the velocity field along a schedule) between a noise image and the target image.
- Inference: a deterministic ODE sampler over the velocity field for image generation; parallel text decoding for the language side.

No external tokenizer, latent encoder, or image decoder is called at inference time. The model is one monolithic network over pixels + text.

## How it works

### Two vision teachers at training time

The hard problem with pixel-space generation is that pixels carry a lot of low-level signal and relatively little high-level semantics, so a from-scratch pixel-space model is slow to learn useful representations. PITA fixes this by distilling two vision teachers into a middle layer during training only:

- A **semantic teacher** (e.g., CLIP/SigLIP-style encoder) distills the high-level content signal.
- A **geometric teacher** distills low-level spatial structure.

The middle-layer features are supervised against both teachers. Because this is distillation into an intermediate representation, the teachers do not need to be called at inference — their knowledge is baked in.

### Guided generation + parallel text decoding

- Single-pass guided generation over pixels using a deterministic ODE sampler.
- Text decoding runs in parallel (bidirectional-style), not autoregressive across image samples, so inference stays fast for interleaved outputs.

### Pixel-space side effects

Because the model operates on raw pixels directly:

- **Local edits preserve the complement exactly.** Masking an area and regenerating leaves every untouched pixel bit-identical — latent-space models cannot guarantee this.
- **Spatial planning** works directly on pixel coordinates.
- **Zero-shot resolution / aspect-ratio extrapolation.** A model trained on $512^2$ can sample $768^2$ or non-square aspect ratios with no fine-tuning, because the pixel grid and velocity field extend naturally.

## Why it matters

- **Challenges the "latent is mandatory" default.** Modern unified multimodal design assumes a latent codec; PITA matches latent baselines at lower sampling cost while opening capabilities latent models cannot offer (pixel-exact edits).
- **Cleaner coupling with downstream tasks.** For editing, segmentation-adjacent tasks, and anything where the output image must stay numerically faithful to an input, pixel-space generation removes a reconstruction loss.
- **Opens the design space.** Teacher-distillation-into-middle-layer is a general trick for closing the "not enough signal" gap when training in a low-level space; the same recipe is plausible for video and audio.

## Gotchas & tricks

- **Training cost concentrates in teacher-matching.** Most of the loss during the early phase is the distillation objective; the flow-matching objective only dominates later. Scheduling the two losses matters.
- **Resolution extrapolation is bounded by frequency content.** Zero-shot sampling at much higher resolutions than training works because the ODE extends naturally, but very high targets expose frequencies the velocity field never learned; artifacts appear.
- **Teacher choice sets the semantic ceiling.** If both teachers are weak at a specific capability (e.g., text in images), the pixel-space student inherits that weakness. Choose teachers whose coverage lines up with the target capability.
- **Benchmark against latent models at matched sampling cost, not matched FID.** PITA's main claim is a cost-quality Pareto point; reporting FID alone obscures it.
- **Inference locality remains the hardest edit axis.** "Change the hat, keep everything else exact" is where pixel-space wins over latent-space diffusion; benchmarks that test exact preservation (not just perceptual similarity) are the right instrument.

## Sources

- Paper: *PITA: Unified Multimodal Flow Modeling in Raw Pixel Space* — Luo, Liu, Wei, Wang, Xia (corr.), USTC / NUS / HKUST(GZ), 2026 — [arXiv:2612.30448](https://arxiv.org/abs/2612.30448). Two-vision-teacher middle-layer distillation, deterministic ODE sampling on pixels, ~50% T2I sampling cost vs. baselines, pixel-exact editing and zero-shot resolution extrapolation.
