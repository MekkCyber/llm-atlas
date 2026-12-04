# Dimension Bottleneck (for Unified Multimodal Models)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A gated low-rank residual path that lets a pretrained VLM host a pixel-generation head without eroding its understanding ability. The pixel head writes into the backbone only through a dimension bottleneck — a small projection with a learnable gate — so generation gradients cannot reshape the full-width residual stream. Introduced in Beers to turn a frozen-style VLM into a full unified multimodal model.

**Prereqs:** [../architectures/transformer-block.md](../architectures/transformer-block.md), [_unified-multimodal-models.md](./_unified-multimodal-models.md)
**Related:** [../architectures/asymmetric-mot.md](../architectures/asymmetric-mot.md) · [../architectures/multi-head-attention.md](../architectures/multi-head-attention.md)

---

## What it is

The naive way to add image generation to a pretrained VLM is to attach a pixel-prediction head to the final hidden states and jointly train both losses. In practice this **degrades understanding** quickly: pixel-reconstruction gradients dominate (they are dense across every spatial token) and reshape the residual stream toward low-level features, breaking the semantic representation the VLM relied on.

The dimension bottleneck is a structural fix. The pixel head's path into the backbone is forced through a **narrow, gated residual** — the only channel through which generation can influence the shared representation. Width of that channel is a hyperparameter; typical setups keep it at 10–20% of the backbone width.

## How it works

At the output of selected backbone layers:

```
h_t          = residual stream (full width d)
h_detail_t   = Linear_down(h_t)                     # d → d_b, with d_b ≪ d
h_gen_t      = sigmoid(g_t) · Linear_up(h_detail_t)  # d_b → d, gated
h_t_next     = h_t + h_gen_t                        # write back through bottleneck
```

- **Down projection** limits how much generation-specific signal reaches the stream.
- **Gate** is per-token (or per-layer) — can be driven by a mode token ("I am generating" vs "I am understanding") so the gate closes in understanding mode.
- **Three transformer blocks** on top of the bottleneck form the pixel-prediction head proper. The head consumes the bottleneck's internal state, not the full backbone, for pixel loss.

Training uses a **progressive schedule**: start with masked image reconstruction only (bottleneck active, text loss disabled or down-weighted), then layer in instruction-based editing with both losses live.

## Why it matters

Hits a precise failure mode of unified multimodal training. Without the bottleneck, pixel gradients re-shape the whole residual stream and VQA scores drop by several points. With the bottleneck, the Beers paper reports that the VLM's understanding score is "nearly preserved" while SOTA UMM generation quality is reached.

This generalizes beyond pixels: any time a new modality head is attached to a strong pretrained model and understanding regresses, a gated bottleneck is a simple, cheap defense.

## Gotchas & tricks

- **Choose $d_b$ carefully**: too narrow and generation quality caps out; too wide and understanding regresses. The paper's working range is roughly $d_b/d \in [0.1, 0.25]$.
- **Gate initialization**: initialize the gate near 0 (bottleneck closed). Open it with a warmup schedule as generation loss stabilizes.
- **Not a LoRA**: LoRA restricts weight updates; the dimension bottleneck restricts *signal flow* at runtime. Combinable with LoRA on the pixel head.
- **Mode-token driven gate** is the simplest conditioning: a dedicated "[GEN]" token forces the gate open, no token leaves it closed.
- **Progressive schedule matters**: skipping the MIR-only stage means understanding regresses before the bottleneck's gate has stabilized.

## Sources

- Paper: *Beers: Unlocking Pixel-Space Generation in Pretrained Vision-Language Model* — 2026 — [arXiv:2612.03216](https://arxiv.org/abs/2612.03216)
