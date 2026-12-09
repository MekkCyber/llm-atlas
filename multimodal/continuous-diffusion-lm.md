# Continuous-diffusion LM
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A **unified multimodal generative model** that produces both text and images through a single **continuous diffusion process** on a shared backbone, rather than coupling an autoregressive text decoder to a diffusion image decoder. Simplifies joint training and improves image generation over AR + discrete-diffusion unified baselines. Still trails autoregressive models on language generation, short captioning, and OCR — where tokens' discreteness pays off.

**Prereqs:** [attention.md](../fundamentals/attention.md)
**Related:** [chain-of-multimodal-thought.md](./chain-of-multimodal-thought.md)

---

## What it is

Unified multimodal models typically pair two differently-shaped generators: autoregressive next-token prediction for text, diffusion (continuous or discrete) for images. The mismatch complicates training (different objectives, different schedulers) and inference.

Continuous-diffusion LMs collapse the mismatch: *everything* — text and image — is generated via continuous diffusion over a shared latent representation. One backbone, one noise schedule, one loss. Text tokens are modeled as continuous embeddings with the same forward noising process as image latents.

## How it works

- **Shared continuous latent space.** Text embeddings and image patch latents live in the same vector space (with modality tags).
- **One forward diffusion.** A single noise schedule adds Gaussian noise to latents of either modality; the model is trained to predict the clean latent (or the noise) from the noisy one and the modality / conditioning tags.
- **Joint training on paired and unpaired corpora.** The unified loss avoids the "which modality's gradient dominates" problem of two-objective training.
- **Sampling.** Standard continuous-diffusion sampling (DDIM / flow-ODE style) produces a sequence of latents; a per-modality decoder maps text latents back to tokens and image latents back to pixels.

## Why it matters

- **Simpler unified architecture.** One loss, one scheduler, one backbone — easier to scale, debug, and ablate.
- **Stronger image generation** than AR and discrete-diffusion unified baselines in the paper's comparisons; strong on vision-centric QA tasks where joint generation shines.
- **Highlights where continuous-diffusion LMs currently plateau.** Language generation, short captioning, and OCR still trail AR models — the discreteness of tokens is a feature these tasks lean on. Points to future work on text-friendly latent spaces or hybrid noise schedules.

## Gotchas & tricks

- **Text latents are not free.** Embedding text into a continuous space and reconstructing it via a decoder is lossy in a way next-token prediction is not. The weaker text numbers in the paper reflect exactly this.
- **OCR regression is diagnostic.** OCR needs exact token-level output; continuous diffusion blurs that boundary. Reports that use OCR as part of a VLM benchmark should be read carefully.
- **Noise schedule tuning is modality-asymmetric in practice.** Image latents and text latents have different spectral properties; a single schedule is a compromise. Some follow-up work uses modality-dependent schedules while keeping the single-loss framing.
- **Classifier-free guidance applies.** As with other continuous-diffusion generators, scale of conditioning signal (text prompt for image, image for text) is tuned via CFG.

## Sources

- Paper: *Unified Continuous Diffusion for Multimodal Modeling* — Jiho Park et al., KAIST AI, 2026 — [arXiv:2612.06732](https://arxiv.org/abs/2612.06732).
- Background: continuous-diffusion LM lines (Diffusion-LM, SEDD, score-based text models) and unified multimodal baselines (Chameleon, Transfusion).
