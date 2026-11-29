# RevFlow
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A generative model that casts image synthesis as *reverse encoding*: instead of denoising from pixel noise to pixels, generate the deep features of a frozen vision encoder first, then shallower features, then pixels. Sampling runs stage-by-stage from semantic to detail, one step per stage. Reports 1.96 FID on ImageNet 256×256 at 690M params after 5 training epochs, and 2.85 FID with a one-step-per-stage sampler.

**Prereqs:** [README](README.md)

---

## What it is

A generative-modeling paradigm that reuses a pre-trained visual encoder's internal feature hierarchy as the *latent space* for generation. The encoder (frozen) extracts features at several depths: shallow features are near-pixels, deep features are near-semantics. Generation runs the hierarchy *in reverse* — produce the deepest feature first (easiest, most semantic), then condition the next-deeper stage on it, down to pixels.

The design slots alongside latent diffusion (LDM, DiT) but makes two changes: (a) the latent space is an *existing* model's features, not a trained VAE's; (b) generation is *hierarchical*, not single-latent.

## How it works

Given a frozen encoder $E$ with intermediate features $f_1 \supset f_2 \supset \ldots \supset f_K$ (shallow → deep), RevFlow trains $K$ small generators:

1. **Stage K** (deepest): generate $\hat f_K$ unconditionally (or class-conditionally).
2. **Stage $k$** (shallower): a flow-matching / diffusion generator maps $\hat f_{k+1} \to \hat f_k$. The target distribution is $f_k \mid f_{k+1}$ from the encoder on real images.
3. **Decode:** a small learned decoder maps $\hat f_1$ to pixels.

Each stage is cheaper than a single end-to-end diffusion over pixels because the latent dimensions are smaller and the transition $f_{k+1} \to f_k$ is simpler than noise → pixel. The paper also introduces *native representation matching* — training the generator to match the encoder's own feature distribution exactly — which enables a one-step-per-stage sampler.

## Why it matters

Latent diffusion has been converging on "generate in a learned latent, decode to pixels" (LDM, DiT, SD3), but the latent is model-specific and trained with a lot of care. RevFlow replaces that bespoke latent with the features of a *pre-existing* vision encoder — free data, no VAE training, strong semantics already learned. The reported numbers (1.96 FID in 5 epochs, 2.85 FID with 1-step-per-stage sampling) are strong enough that this is worth watching: fast training is a big deal for ablation-heavy generative research.

## Gotchas & tricks

- **Encoder choice sets the ceiling.** Features from a stronger encoder (DINOv3, SigLIP) give better semantics; a weak encoder caps RevFlow's quality independent of the generator stack.
- **Stages don't have to match encoder depths.** The paper uses 4 stages for a much deeper encoder — stages are a budget decision, and clustering several encoder depths into one stage is fine.
- **One-step sampling needs native representation matching.** Without it, each stage still wants multi-step flow matching to hit top FID. With it, one step per stage gives 2.85 FID — the extra loss term is doing the main work there.
- **Not obviously suited to video / audio.** The reverse-encoding story depends on having a pre-trained encoder with a good semantic top. Video encoders are weaker at that; audio encoders are patchier still. Stays image-first for now.
- **Representations aren't pixels.** The decoder still has to render; that's a separate 89M model trained with 30.25 dB PSNR reconstruction loss. Don't forget it in model-size accounting.

## Sources

- Paper: *Generation as Reverse Encoding* — 2026 — [arXiv:2611.34782](https://arxiv.org/abs/2611.34782).
- Related: *Latent Diffusion Models (LDM)* — Rombach et al., 2022.
- Related: *DiT: Scalable Diffusion Models with Transformers* — Peebles & Xie, 2023.
