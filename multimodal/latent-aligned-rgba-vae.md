# Latent-Aligned RGB/RGBA VAE

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A pair of VAEs for RGB and RGBA (RGB + alpha) image generation that share the same **latent space**: a diffusion model trained to generate the RGB latent can swap in the RGBA decoder **without retraining** and produce transparent images. Trained with VFM-alignment on RGB first; RGBA VAE's input/output layers are extended to 4 channels and continued-trained on mixed opaque + transparent images with an alpha-aware VFM loss. Introduced in Qwen-Image-2.1 to serve opaque and transparent generation from one backbone.

**Prereqs:** [attention](../fundamentals/attention.md), [transformer-block](../architectures/transformer-block.md)
**Related:** [hybrid-granularity-causal-attention](hybrid-granularity-causal-attention.md), [decoupled-rgb-rgba-posttraining](decoupled-rgb-rgba-posttraining.md)

---

## What it is

Transparent image generation (RGBA) has historically required either (a) a separate model with a different latent space from the RGB model, (b) an alpha-prediction head bolted onto an RGB generator, or (c) layer-based decomposition at inference time. All three fragment the ecosystem — RGBA generators cannot reuse RGB weights.

Qwen-Image-2.1's RGB/RGBA VAE pair is co-designed so that **both decoders project from the same latent manifold**. Train the diffusion backbone in that latent space, and whichever decoder you use at inference time determines the output modality. No retraining of the backbone is needed to add an alpha channel.

## How it works

1. **Train the RGB VAE** with the usual reconstruction + GAN losses plus a **VFM-alignment loss**: the VAE's encoder features must align with a frozen visual-foundation-model (e.g., CLIP / SigLIP) on RGB images. This anchors the latent space to a semantically meaningful one.
2. **Initialize the RGBA VAE** from the RGB VAE's weights. Extend input and output layers from 3 channels to 4 (RGB + alpha).
3. **Continue-train the RGBA VAE** on a mix of opaque and transparent images with an **alpha-aware VFM loss** — a VFM-alignment term that accounts for the alpha channel when computing the semantic alignment. The reconstruction loss covers both RGB and alpha.
4. **Latent alignment check**: for an RGB image, the RGB VAE's latent and the RGBA VAE's latent (with alpha = 1) must be approximately equal. The paper's training explicitly preserves this. The RGBA decoder correctly decodes a latent produced by the RGB encoder.

At diffusion-backbone training time, use the RGB VAE's latent space. At inference, choose the RGB decoder (opaque output) or the RGBA decoder (transparent output) depending on the request.

## Why it matters

- One diffusion backbone handles both opaque and transparent generation. No duplicate training cost, no duplicate serving footprint.
- Transparent images at near-opaque quality: Qwen-Image-2.1 reports RGBA VAE reconstruction PSNR 33.08 / SSIM 0.917 / LPIPS 0.030 vs RGB 33.30 / 0.922 / 0.036. Alpha costs ~0.2 dB PSNR.
- Generalizes conceptually: the same "co-trained VAEs sharing a latent manifold" recipe should extend to depth, normal maps, segmentation masks — any modality that can be expressed as additional channels over an RGB base.

## Gotchas & tricks

- The VFM-alignment loss is the lever that keeps the two latent spaces aligned; omitting it lets the RGBA VAE drift away from RGB during continued training.
- Alpha-aware VFM: computing alignment features on RGBA requires a design choice — alpha-mask the RGB before feeding the VFM, or feed 4-channel directly. The paper uses the former.
- Latent alignment is approximate, not exact. A diffusion model trained only on RGB will see a small distribution shift when its latents are decoded via the RGBA decoder; fine-tuning the backbone on transparent data (as in Qwen-Image-2.1's Stage 3) closes that gap.
- Not a substitute for proper transparency training. Generating sharp alpha mattes still requires transparency-aware post-training (see [decoupled-rgb-rgba-posttraining](decoupled-rgb-rgba-posttraining.md)).
- Only demonstrated for RGB ↔ RGBA; extensions to depth/normal haven't been reported.

## Sources

- Paper: *Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model* — Qwen team, Alibaba — arXiv:2612.18943. VAE section and reconstruction numbers.
- Background: *Diffusion with VFM alignment* — recent literature on anchoring VAE latents to visual-foundation-model features, which the alpha-aware extension builds on.
