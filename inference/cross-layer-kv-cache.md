# Cross-Layer KV Cache (Shared int4 Token)
*Depth — compress a token's keys and values across all layers into one shared low-bit code, attended to directly without unpacking.*

**TL;DR:** Standard KV caching stores each layer's K and V in bf16 (or fp16). *The 2KB Token* (2026) proposes packing all layers' keys and values for a single token into one shared ~2 KB int4 code and attending to it directly inside a fused kernel. No per-layer unpack, no decode step before matmul. Preserves ~99% of bf16 accuracy on LongBench and matches bf16 on 32k RULER needle retrieval, with large batch-size and speed gains on a single 24 GB GPU.

**Prereqs:** [fp8](../quantization/fp8.md), [_number-formats](../quantization/_number-formats.md), [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../architectures/mla.md](../architectures/mla.md), [../architectures/multi-head-attention.md](../architectures/multi-head-attention.md)

---

## What it is

KV cache in a dense $L$-layer, $H$-head model stores $2 \cdot L \cdot H \cdot d_h$ scalars per token per layer (bf16). For a 70B-class model at 128k context, this is the dominant inference memory cost — often 10–40× the model weights' bf16 footprint for a single long-context request.

Two independent axes of compression exist:

1. **Within-layer compression** — share across heads (GQA/MQA) or compress K/V into a per-layer latent (MLA).
2. **Across-layer compression** — share one representation between multiple layers' attention, so you store one copy per token instead of $L$.

This technique does both at once: one int4 code per token, shared across all $L$ layers, with a fused attention kernel that attends directly to the packed code without unpacking.

## How it works

### The shared code

Each token is represented, across the entire stack, by a single packed code of about 2 KB (the exact bit-count depends on the model's width; the paper's target is ~2048 bytes). Internally this code is int4 — one sign + 3-bit mantissa, or similar, with per-group scales.

All $L$ layers' attention heads read from the same code. Each layer's query multiplies into reconstructed keys/values via *layer-indexed* up-projections or masks that live in the attention kernel's constants, not the cache.

### Fused int4 attention kernel

Naively you would: load code → dequantize to bf16 → compute $QK^\top$ → softmax → attend to V. That defeats the point: the dequantized bf16 K/V matches full KV cache size in memory bandwidth.

The paper's kernel instead: load the int4 code once into shared memory and compute $QK^\top$ directly against the int4 values, using the per-group scales as broadcast multipliers inside the matmul. V attend is likewise computed with int4 V. The fused kernel never materializes bf16 K or V in global memory.

### Training

Representation is learned, not post-hoc quantized: the model is trained (or fine-tuned) with the compressed code in place, so the layer-wise up-projections and the code structure co-adapt.

## Why it matters

- **Serving memory is the main cost of long context.** Cutting KV cache by an order of magnitude at near-zero quality loss directly translates to more concurrent sequences or longer contexts per GPU.
- **Consumer GPUs for long context.** Matching bf16 on 32k RULER needle retrieval while fitting in 24 GB changes what laptops and single-GPU servers can serve.
- **Composable with MLA / GQA.** Within-layer compression and across-layer sharing are orthogonal. In principle you can stack this on top of MLA — not demonstrated in the paper.

## Gotchas & tricks

- **Kernel support is the whole game.** Without a fused int4 attention kernel, the technique is a loss — you pay the dequant cost on every attention step.
- **Pre-training vs retrofitting.** The paper trains the compressed representation jointly. A naive post-hoc application to a bf16 model and shimming the kernel is likely to drop quality substantially.
- **Layer heterogeneity.** Not every layer stores the same information with the same precision requirement. The paper's single-shared-code may be worse than per-group codes for models that develop heterogeneous attention patterns — needs ablation at scale.
- **Doesn't help attention FLOPs.** The compression is on bytes stored and moved, not on arithmetic work. For compute-bound regimes (very long prefill), this is less of a win than for memory-bound decode.
- **Numerical range in int4.** Careful calibration of per-group scales is required to keep the sink-token key sharp (see [../architectures/attention-sinks.md](../architectures/attention-sinks.md)) — if the sink's key gets smeared by int4 rounding, long-context quality degrades.

## Sources

- Paper: *The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache* — 2026 — the fused-kernel, train-from-scratch recipe.
- Related: *DeepSeek-V2: MLA* — DeepSeek, 2024 — within-layer latent compression.
- Related: *GQA: Training Generalized Multi-Query Transformer Models* — Ainslie et al., 2023 — head-sharing precursor.
