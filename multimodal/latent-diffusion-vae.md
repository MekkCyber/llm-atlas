# Diffusion-Guided VAE (GuaVAE)
*Depth — self-supervising the VAE of a latent-diffusion model using the diffusion model itself as its representational teacher.*

**TL;DR:** Latent diffusion models need a VAE that compresses images into a space where the diffusion backbone trains well. The dominant fix has been to supervise the VAE with an external vision encoder (DINOv2, SigLIP). GuaVAE argues you can use the diffusion model itself: a frozen teacher diffusion at low noise provides feature targets; a trainable student uses classifier-free guidance to sharpen those; gradients flow through the student into the VAE encoder. On ImageNet 256×256 it reaches gFID 3.73 without guidance, 1.43 with — approaching DINO-supervised VAEs, without the external encoder.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../multimodal/README.md](../multimodal/README.md)

---

## What it is

A VAE training objective for latent diffusion that replaces an external visual encoder with the diffusion model itself. Three pieces:

- **Frozen teacher diffusion** at low noise produces target features from the latent.
- **Trainable student diffusion** matches those features. Classifier-free guidance is applied to amplify the class-specific signal, so the student's targets are informative rather than generic.
- **Gradient path.** The student's feature-matching loss backpropagates all the way into the VAE encoder, retraining the VAE to produce latents that the student (and hence the eventual diffusion model) finds easy to work with.

## How it works

```
image x ──▶  VAE encoder (trainable)  ──▶  latent z
                                             │
                                  ┌──────────┴──────────┐
                                  ▼                     ▼
                    frozen teacher DM (low noise) ──▶ features f_T
                                                      │
                    trainable student DM ──▶ features f_S   ├─▶  loss = L(f_S, f_T) with CFG
                                                              │
                                                              ▼
                                                     ∇ back into VAE encoder
```

The loss is a feature-level reconstruction with CFG-weighted targets. The VAE is updated by backprop through the student. Because the teacher is frozen, this is distillation into both the student *and* the VAE simultaneously — the VAE learns to produce latents whose features are easy for the student to reproduce under CFG.

## Why it matters

The "VAE for latent diffusion" problem has been solved with heavier and heavier external supervision — DINOv2, SigLIP, foundation vision encoders. Those pre-trained encoders are expensive, bring their own biases, and lock the latent-diffusion stack into whatever training distribution they came from. GuaVAE removes that dependency: the diffusion model itself is the right supervisor, because the ultimate quality metric is "does the diffusion model generate well in this latent space?"

Gains grow with backbone size, which argues the technique scales with the diffusion model rather than plateauing at some fixed capacity.

## Gotchas & tricks

- Low teacher noise is critical — at high noise the targets are too stochastic to be useful supervision.
- CFG weighting is load-bearing; without it, targets collapse toward the unconditional mean and VAE quality stalls.
- Joint stability: naive end-to-end training can oscillate. Freezing the VAE for a warmup, then opening it up, is more stable in practice.

## Sources

- Paper: GuaVAE: Guidance-Aligned End-to-End VAE Training for Latent Diffusion — Andrey Chugunov, Maksim Nakhodnov, Aibek Alanov — arXiv:2611.41506 — [AlphaXiv](https://www.alphaxiv.org/abs/2611.41506)
