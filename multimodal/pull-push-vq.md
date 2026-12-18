# Pull-Push Vector Quantization (PPVQ)
*Depth — training a VQ codebook using only the reconstruction loss, by spreading its gradient to every code via a Gaussian kernel.*

**TL;DR:** Standard nearest-code VQ gives a gradient to only the one selected code, so training leans on *auxiliary* codebook and commitment losses that optimise encoder-space distance rather than reconstruction quality. PPVQ instead sends the reconstruction gradient to every code, weighted by a Gaussian kernel of its distance to the encoder output, so each code is pulled toward helpful features and pushed away from harmful ones. Auxiliary losses disappear; every code stays live.

**Prereqs:** [../fundamentals/_tokenization.md](../fundamentals/_tokenization.md), [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../quantization/_number-formats.md](../quantization/_number-formats.md), [README.md](README.md)

---

## What it is

A training rule for the discrete tokenizers used in autoregressive and masked image / video generators (FVQ, IBQ, LFQ, VQ-VAE family). It replaces argmin assignment's zero-gradient path for non-winning codes with a smooth, reconstruction-grounded signal to *all* codes.

## How it works

Let `z` be the encoder output and `{c_k}` the codebook. Standard VQ computes `k* = argmin_k ||z - c_k||` and passes the reconstruction gradient only to `c_{k*}` via the straight-through estimator. The codebook and commitment losses are tacked on so other codes receive any signal at all.

PPVQ assigns a soft weight to every code:

```
w_k ∝ exp(-||z - c_k||² / σ²)
```

The reconstruction loss gradient is then passed to each `c_k` proportionally to `w_k`. Codes close to `z` get a large pull signal; distant ones get a tiny push. The forward pass can still select a single code (hard assignment for the decoder), but the backward pass is dense.

Because the signal now comes from the *reconstruction* loss, there is no need to additionally minimise `||z - c_k||` as an auxiliary objective — the problem of unused codes is solved by the dense gradient, not by a separate pressure.

## Why it matters

VQ tokenizers sit under most non-latent image / video generators. Removing auxiliary losses:

- Simplifies the recipe (no commitment weight, no EMA codebook updates needed).
- Lowers reconstruction FID (rFID) and downstream generation FID (gFID) on ImageNet 256×256 when swapped into FVQ and IBQ across codebook sizes.
- Pairs especially well with **joint tokenizer-generator training** (GEAR), where gFID drops **18–30%** vs. IBQ.

## Gotchas & tricks

- `σ` controls kernel sharpness: too small and PPVQ degenerates to nearest-code; too large and gradients smear across unrelated codes.
- Forward pass still uses a *hard* assignment — the decoder does not see a weighted mixture of codes. Only the backward pass is dense.
- Expect better dead-code rates and longer effective codebook lifetimes; monitor codebook perplexity rather than assuming all codes are being used.
- GEAR-style joint training compounds gains but can destabilise if tokenizer and generator learning rates aren't balanced.

## Sources

- Paper: *Pull-Push Vector Quantization: Learning Every Code without Auxiliary Losses* — Kim, Lee, Park, Yang, Kim, 2026 — [arXiv:2612.21769](https://arxiv.org/abs/2612.21769)
