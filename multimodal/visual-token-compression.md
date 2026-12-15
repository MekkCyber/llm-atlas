# Visual Token Compression

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** VLMs encode images into hundreds or thousands of visual tokens that dominate inference cost. Visual token compression reduces that count — pooling, merging, pruning, or learned compression — ideally without retraining the LLM decoder. The 2026 ResiSight recipe trains **one decoder that works across visual-token budgets** via on-policy self-distillation, so a single model can be served at any compression ratio.

**Prereqs:** [attention](../fundamentals/attention.md), [transformer-block](../architectures/transformer-block.md)
**Related:** [dit](dit.md)

---

## What it is

A modern VLM reads an image as a sequence of visual tokens produced by a vision encoder (SigLIP / CLIP / ViT). Typical token counts per image: 256–1024 for moderate resolution, 2–4k for high resolution, 10k+ for tiled high-res inputs. During decode, every output token attends to all visual tokens — so visual tokens dominate the KV cache and the attention compute.

Visual token compression reduces the number of visual tokens the decoder sees. Common families:

- **Pooling / merging** — average or learned-weighted-sum adjacent tokens.
- **Pruning** — drop low-saliency tokens by attention score.
- **Perceiver-style resampling** — a fixed-size latent queries the full visual sequence and produces a compressed representation.
- **Budget-agnostic decoding (ResiSight)** — one decoder trained to handle any budget via on-policy self-distillation.

## How it works (ResiSight budget-agnostic variant)

Instead of training N separate decoders at N budgets:

1. At each training step, sample a visual-token budget $b$ and construct both the full-budget prefix and the compressed prefix (at budget $b$).
2. Roll out responses from the full-budget decoder — treat these as the on-policy target for the compressed path.
3. Distill the compressed path toward the full-budget rollouts.
4. Repeat across budgets so the decoder learns to recover information at any $b$.

At inference, the serving system picks a budget per request (or per batch), and the same decoder handles it. No swap, no per-budget fine-tune.

## Why it matters

- Visual tokens are the dominant VLM cost. Halving the visual-token count ≈ halves the prefill cost and the KV cache for that prefix.
- Shipping N budget-specific decoders is operationally painful; a budget-agnostic model removes that choice from serving.
- Compression ratios can then be *per-request* — a thumbnail description runs at 64 tokens; a detailed OCR query at full budget — without re-swapping weights.

## Gotchas & tricks

- Naïve static pooling / pruning hurts most at aggressive compression (>8×); on-policy distillation specifically closes that regime.
- Compression interacts with the vision encoder: tokens from a SigLIP-like encoder are smoother and more compressible than from a patchified ViT.
- Not all tasks compress equally. Dense prediction (OCR, chart reading) resists compression; summary / classification tolerate it well. A single global budget can still underfit OCR-heavy traffic.
- For video VLMs the compression has to be temporally coherent — randomly pruning frames breaks motion understanding.

## Sources

- Paper: *ResiSight: Adapting Decoders to Visual Token Compression via On-Policy Self-Distillation* — Jiatong Si, Zhengyang Liang, Zhihan Zhang, Lizi Liao — Singapore Management University — arXiv:2612.16368.
- Background: *Flamingo* — Alayrac et al., 2022 — perceiver-resampler as an early compression technique.
- Background: *LLaVA-NeXT / Qwen2-VL* — token-merging and dynamic resolution as widely deployed baselines.
