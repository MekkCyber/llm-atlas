# Frame Attention

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A sparse-attention scheme for **video diffusion transformers** (video DiTs) that treats attention output as a mixture of per-region contributions: a small number of key blocks get exact softmax attention, and the rest are reconstructed at low cost. With ~10% of the attention budget spent on exact compute, Frame Attention matches dense-attention video quality — the closest reconstruction among compared sparse-attention variants.

**Prereqs:** [multi-head-attention](multi-head-attention.md), [attention](../fundamentals/attention.md)
**Related:** [mla](mla.md), [transformer-block](transformer-block.md)

---

## What it is

Video DiTs apply self-attention over a long spatiotemporal token sequence — thousands of patches per frame times dozens of frames. That sequence is quadratic in attention compute and dominates generation latency.

Prior sparse-attention methods accelerate this by computing softmax over a *subset* of key blocks (block-sparse, strided, routed). They all ask one question: *which blocks matter?* Frame Attention argues that is the wrong frame: attention output is a mixture over regions, so the right decomposition separates **how much attention a region receives** (its weight in the mixture) from **how that region's output is computed** (exact vs approximated).

## How it works

For each query block, Frame Attention:

1. **Routes a small set of key blocks** to exact softmax attention — the ones the mixture model says carry most of the attention mass. Routing is frame-aware: within-frame blocks and nearby-frame blocks are favored, with learned routing scores correcting for content.
2. **Approximates the remaining blocks** via a cheap pooled / low-rank reconstruction of their contribution. These blocks never see a full dot-product computation; their effect on the output is estimated from a compressed summary.
3. **Mixes the two** into a single attention output that is mathematically a weighted sum of exact and approximated per-region outputs.

Only step 1 is quadratic; step 2 is linear in the number of approximated blocks. The routing budget (how many blocks are "exact") is the main knob — the paper's headline point is 10% exact.

## Why it matters

- Video diffusion is attention-bound at inference; a 10× cut in exact-attention compute closes most of the latency gap to image-gen.
- Decouples two ideas that block-sparse / strided attention conflate: *which regions matter* (routing) and *what to do with the rest* (approximation).
- Plugs into any DiT backbone — no architecture change, no retraining of the base model required beyond fine-tuning on the routing + reconstruction heads.

## Gotchas & tricks

- The routing has to be *frame-aware*: naive top-k over the whole spatiotemporal sequence misroutes because within-frame blocks dominate the mass. Explicitly biasing toward temporally local blocks keeps motion coherent.
- The reconstruction quality of the approximated blocks matters more than their routing — if the low-rank approximation is bad, saving 90% of exact attention buys you nothing.
- Resolution transfer: the paper shows the method transfers across generation resolutions, but routing budgets need re-tuning per resolution (higher res has more redundant blocks).
- Not evaluated outside video DiTs. The mixture framing should generalize to text DiTs and 3D generation but that is not yet demonstrated.

## Sources

- Paper: *Frame Attention: Frame-Aware Sparse Attention for Efficient Video Diffusion* — Jusen Du, Yuyang Zhao, Yu Cheng, Song Han, Han Cai — arXiv:2612.16349.
