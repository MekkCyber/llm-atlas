# Canonical Latent Hub

*Depth — an O(N) VAE-alignment pattern that replaces pairwise bridges between encoders with a single shared canonical latent space.*

**TL;DR:** Joint image/video diffusion pipelines keep accumulating VAEs — one per domain, codec, or temporal rate — and the usual way to combine them is to train pairwise bridges between every pair of latent spaces. That scales as $O(N^2)$ in training cost and complexity. UniLatent replaces it with a **single canonical latent space** and trains each VAE's adapter against a **frozen shared substrate**, so each new encoder costs one adapter rather than $N$.

**Prereqs:** [README](README.md)
**Related:** [latent-bridging](latent-bridging.md)

---

## What it is

Given $N$ VAEs with latent spaces $\mathcal{Z}_1, \dots, \mathcal{Z}_N$ and a downstream generative or multimodal model that wants to consume any of them interchangeably, there are two strategies:

- **Pairwise bridges.** Train $\binom{N}{2}$ adapters, one per unordered pair, to map between latent spaces.
- **Canonical hub.** Choose (or learn) a canonical latent space $\mathcal{Z}^\star$ and a *frozen shared substrate* (a small backbone operating in $\mathcal{Z}^\star$). Train one adapter per VAE: $\mathcal{Z}_i \leftrightarrow \mathcal{Z}^\star$. Total cost: $O(N)$ adapters.

Adding a new encoder requires exactly one adapter; prior encoders are untouched.

## How it works

1. **Define the canonical space and substrate.** $\mathcal{Z}^\star$ is typically the largest or most general latent space; the substrate is a frozen backbone (possibly the diffusion UNet itself) that operates in it.
2. **Per-VAE adapter.** A small bidirectional MLP or 1D-conv pair maps $\mathcal{Z}_i \leftrightarrow \mathcal{Z}^\star$.
3. **Train each adapter against the frozen substrate.** The substrate provides a consistent downstream signal; adapters are trained to match reconstruction and (optionally) downstream task losses through the frozen backbone.
4. **At inference**, any upstream VAE feeds through its adapter into $\mathcal{Z}^\star$ for shared downstream processing; any output head can read from $\mathcal{Z}^\star$ via the reverse adapter to a target VAE's latent.

Because the substrate is frozen, adapter training is independent across encoders and parallelizes naturally.

## Why it matters

- **Factorial → linear.** Adding the 10th VAE used to cost 45 adapter pairs; now it costs one.
- **Mirrors the MLLM pattern.** "Many vision encoders → one shared LM" was the breakthrough factoring for VLMs; the canonical-hub recipe is the VAE analogue for generative stacks.
- **Decouples encoder research from downstream model.** Research teams can iterate on new VAEs without destabilizing the shared backbone.
- **Supports heterogeneous image/video VAEs.** Temporal-rate differences, token-count differences, and channel-count differences are all absorbed by the per-VAE adapters.

## Gotchas & tricks

- **Choice of canonical space matters more than it looks.** Picking a space too narrow bottlenecks every encoder; picking the richest may force high-rank adapters for the lean encoders. A middle-ground, slightly oversized canonical latent usually works best.
- **Frozen substrate requires high-quality seed training.** The substrate is trained once on broad data; if it's undertrained, adapter-only tuning will underperform pairwise bridges.
- **Adapters are not VAEs.** Don't give them reconstruction losses they can't satisfy — pair-match on reconstructions when encoders share a modality, feature-match when they don't.
- **Reverse adapters degrade if encoder changes.** A new VAE version requires re-training its reverse adapter; this is still cheaper than retraining pairwise bridges.
- **Doesn't replace joint training when it matters.** For a single new end-to-end model, joint training can still edge out adapter-only; the canonical hub wins when you expect to add many encoders over time.

## Sources

- Paper: *UniLatent: Scalable Latent Alignment Across Heterogeneous Image and Video VAEs* — 2026 — [arXiv:2612.40750](https://arxiv.org/abs/2612.40750).
- Analogy: MLLM pattern of multiple vision encoders feeding one shared LM via per-encoder projection layers.
