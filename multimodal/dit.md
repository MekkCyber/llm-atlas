# Diffusion Transformer (DiT)

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A transformer backbone for diffusion generative models: the U-Net of classical diffusion is replaced by a plain transformer block stack operating on patch tokens. DiT is the backbone behind modern image and video generation (SD3, Flux, Sora-class systems, Qwen-Image-2.1) because it scales cleanly with parameters and compute, inherits all the transformer-engineering stack, and unifies multimodal generation around one architecture.

**Prereqs:** [transformer-block](../architectures/transformer-block.md), [attention](../fundamentals/attention.md), [multi-head-attention](../architectures/multi-head-attention.md)
**Related:** [frame-attention](../architectures/frame-attention.md), [visual-token-compression](visual-token-compression.md)

---

## What it is

Classical latent diffusion (Stable Diffusion 1.x / 2.x) uses a convolutional U-Net to denoise a latent image. The U-Net is domain-specific: its downsampling/upsampling stages and skip connections are tuned for 2D grids and do not generalize to video or non-grid modalities.

DiT replaces that U-Net with a pure transformer applied to **patch tokens** of the noisy latent. A DiT step is:

1. Patchify the noisy latent into a sequence of token embeddings.
2. Condition each block on the diffusion timestep and (optionally) text / class labels via adaptive layernorm or cross-attention.
3. Run the stack of transformer blocks over the patch sequence.
4. Un-patchify back to the latent shape; predict either the noise or the clean latent.

Repeat across sampler steps.

## How it works

The transformer blocks are standard self-attention + FFN with pre-norm, differing from a text transformer only in:

- **Conditioning.** Timestep (and optionally text embedding) is injected either by (a) adaLN-style modulation of layer-norm scales, or (b) cross-attention from text tokens to patch tokens. SD3 / Flux use adaLN-style; some hybrids use cross-attention.
- **Positional encoding.** 2D (or 3D for video) positional encodings over the patch grid; RoPE variants work well.
- **Patch size.** Typical patch size is 2×2 at the latent resolution. Smaller patch = more tokens = higher fidelity but quadratic attention.

For video, patches are spatiotemporal (2×2×2 or similar); the attention sequence is frames × spatial-tokens. This is where video DiTs become attention-bound and techniques like [frame-attention](../architectures/frame-attention.md) matter.

## Why it matters

- **Scales like LLMs.** DiT performance improves predictably with parameter count and compute, following transformer scaling laws rather than U-Net saturation. SD3, Flux, and Qwen-Image are all scaling-law-driven DiTs.
- **Unifies modalities.** The same architecture handles image, video, and 3D generation. A video DiT and an image DiT differ only in patchification.
- **Lets you reuse the transformer stack.** FlashAttention, MoE, long-context tricks, quantization — everything developed for LLMs transfers.

## Gotchas & tricks

- **Conditioning choice matters.** adaLN-style modulation is parameter-cheap and SOTA at high scale; cross-attention is simpler but adds parameters linear in sequence length. SD3 found adaLN-zero init important for stability.
- **Patch size is a quality-vs-cost knob.** Halving patch size quadruples sequence length. Hybrid approaches (small patches at low noise, large patches at high noise) are an open area.
- **Positional encoding has to extrapolate.** DiTs trained at one resolution are routinely sampled at another; RoPE-style PE generalizes better than learned PE.
- **The VAE is the quality floor.** DiT cannot generate what the VAE cannot represent. Modern releases (Flux, Qwen-Image-2.1) ship redesigned VAEs alongside the DiT.

## Sources

- Paper: *Scalable Diffusion Models with Transformers (DiT)* — William Peebles, Saining Xie, 2023 — the original DiT formulation.
- Paper: *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* — Esser et al., 2024 — SD3's MM-DiT.
- Paper: *Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model* — Alibaba Qwen, 2026 — arXiv:2612.18943. Redesigned VAE + DiT backbone.
- Paper: *Frame Attention* — Du et al., 2026 — sparse attention tailored to video DiTs.
