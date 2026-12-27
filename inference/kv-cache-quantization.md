# KV Cache Quantization
*Depth — compressing the KV cache to low bitwidth so long-context serving fits in memory, and attending to the compressed form directly.*

**TL;DR:** The KV cache dominates memory and bandwidth at long context. Classic approaches shrink the cache to int8/int4 for storage, then dequantize back to bf16 to compute attention — paying twice. The "2 KB Token" line of work bakes the quantization scheme into the attention kernel itself, attending to the packed low-bit code directly with a fused Triton kernel. Reaches 2 KB (and with SnapKV, 1 KB) per token at near-bf16 quality.

**Prereqs:** [attention](../fundamentals/attention.md), [fp8](../quantization/fp8.md), [_number-formats](../quantization/_number-formats.md)
**Related:** [mla](../architectures/mla.md), [attention-sinks](attention-sinks.md)

---

## What it is

A KV cache stores, for every token in context, every layer's key and value vectors for every head. At long context this is tens to hundreds of GB per sequence. KV-cache quantization encodes each entry in fewer bits (int8, int4, or a shared low-bit code) to reduce footprint and bandwidth.

The modern variant ("2 KB Token" style) goes further: **a single shared int4 code represents every layer's K and V for one token**, and attention runs on the packed code without dequantizing to bf16. Each layer reads only its slice of the code.

## How it works

Classic (per-layer) KV quantization:

- Store `K_l, V_l` as int8/int4 with per-token or per-group scales.
- At attention time, dequantize to bf16, run attention, discard.

Cross-layer shared-code quantization (2 KB Token):

1. **Train an encoder/decoder pair** offline: the encoder compresses one token's full (K_1, V_1, …, K_L, V_L) into a single int4 code of fixed size (e.g. 2 KB total). The base model weights stay **frozen**.
2. **Supervise with self-distilled KL** against the bf16 model's behaviour.
3. **At inference**, store only the int4 codes. A fused Triton kernel computes attention **directly on the packed code** — each layer reads its slice without materializing bf16 tensors.
4. Optionally combine with **SnapKV** (importance-based eviction) to reach 1 KB/token.

## Why it matters

- **Memory**: 2 KB/token means 32k context in ~64 MB instead of ~16 GB. Enables many-concurrent-sequence serving on small GPUs (64 concurrent 32k sequences on a single 24 GB L4 is reported).
- **Bandwidth**: the attention kernel reads and writes the packed form, so GPU memory bandwidth savings scale directly with the compression ratio. The paper reports faster decode than FlashDecoding bf16 at matched batch.
- **Quality floor is high**: 98.8–99.3% of bf16 LongBench accuracy, matches bf16 on 32k RULER needle retrieval — i.e. the lossy encoding is nearly information-preserving for attention's purposes.

## Gotchas & tricks

- Requires a dedicated encoder/decoder trained for the specific base model and architecture — not drop-in.
- Fused kernel must know the code's packing layout; a naive implementation that unpacks to bf16 before attention gives up most of the speed.
- Extreme compression (below ~1 KB/token) starts to hurt long-context retrieval.
- Composes with KV *selection* methods (SnapKV, H2O) that drop tokens entirely — orthogonal savings.
- Not the same as **MLA** (DeepSeek), which projects K/V to a low-rank latent at the *model* level and requires retraining of the base.

## Sources

- Paper: *The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache* — anonymous, 2026 — https://arxiv.org/abs/2612.40502
- Background: *SnapKV: LLM Knows What You are Looking for Before Generation* — Li et al., 2024 — https://arxiv.org/abs/2404.14469
- Background: *MLA* in DeepSeek-V2 — https://arxiv.org/abs/2405.04434
