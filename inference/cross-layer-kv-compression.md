# Cross-Layer KV Compression (The 2KB Token)

*Depth — compress every layer's K and V for a token into one shared int4 code, and attend directly on that code.*

**TL;DR:** Instead of storing per-layer K and V per token, learn **one shared 2 KB int4 code** per token that the attention kernel can read **without dequantizing** to bf16. A frozen model's linear encoder and decoder are trained with self-distilled KL. Reported: ~**99% of bf16 accuracy** on LongBench for Qwen3-4B and Llama-3.1-8B-Instruct, **faster decoding** than FlashDecoding-bf16 on a 24 GB L4, and **21–32× larger serving batches** in the same memory.

**Prereqs:** [attention](../fundamentals/attention.md), [mla](../architectures/mla.md), [_number-formats](../quantization/_number-formats.md)
**Related:** [inference/README.md](README.md), [fp8](../quantization/fp8.md)

---

## What it is

A KV-cache representation and an attention kernel, co-designed. The KV cache no longer holds per-layer K and V in bf16; it holds **one shared int4 code** per token, 2 KB in size. The attention kernel reads the code directly — no unpack step, no bf16 KV tensors materialized in memory.

Three artifacts make it work:

1. A frozen base model (Qwen3-4B or Llama-3.1-8B-Instruct in the paper's experiments).
2. A **linear encoder** that maps the model's full per-layer K/V into the 2 KB int4 code. Shared across layers.
3. A **fused Triton attention kernel** that computes attention scores and output directly from the int4 code without reconstructing K/V.

Training: self-distilled KL against the frozen bf16 teacher, which fits the encoder/decoder weights only.

---

## How it works

### The redundancy premise

Per-layer K/V across layers is highly correlated for a given token. MLA exploited this at the head level by sharing one latent across heads within a layer; this paper exploits it one step further — sharing across *layers* as well.

### The code

- **One int4 code per token**, 2 KB in size.
- "Shared across layers" means a single code captures the information every layer's attention needs.
- int4 means 8192 four-bit values per code (2 KB = 16384 bits ÷ 4).

### Attention on the code

Standard pipelines dequantize KV to bf16 before attention. This paper fuses that step: the Triton kernel reads int4 lanes, computes dot products in low precision with mixed-precision accumulation, and writes outputs in bf16. The int4 KV never becomes a bf16 tensor in memory.

### Training

- Freeze the base model.
- Train the encoder + decoder with **self-distilled KL** against the base's bf16 attention outputs.
- Backbone weights never update.

### Results

- **~99% exact bf16 accuracy** on LongBench across Qwen3-4B and Llama-3.1-8B-Instruct.
- **Faster decoding** than FlashDecoding-bf16 on a 24 GB L4 — the fused-int4 kernel beats bf16 even before accounting for memory.
- **21–32× serving batch** in the same memory, from the smaller per-token KV footprint.

## Why it matters

- **KV cache has been the dominant inference cost at long context.** Shrinking it 10–30× changes serving economics directly — not a kernel-level speedup, a cost-structure speedup.
- **Direct successor to MLA.** [MLA](../architectures/mla.md) compresses KV at latent width within a layer. This method extends the same insight across layers and takes the representation sub-byte.
- **Drop-in for a trained model.** The base model is frozen; only encoder/decoder need training. Models in production can adopt this without retraining.

## Gotchas & tricks

- **The ~99% is a benchmark-level average.** Per-task loss on the hardest LongBench tasks will be larger than 1%. Validate on the task distribution you care about.
- **Fused int4 kernel is hardware-specific.** The 24 GB L4 numbers are Triton + a specific GPU family; porting to H100 / MI300 / TPU is work.
- **Encoder is linear, decoder is small — but not free.** Encoder/decoder compute lives in every token forward; total FLOPs go up slightly, which is more than paid for by the kernel-level KV read savings in memory-bandwidth-bound regimes.
- **Self-distilled KL target is the frozen model.** If the base changes (post-training, further fine-tune), the encoder/decoder need to be re-trained.
- **Long-context behavior past LongBench is unverified.** The LongBench results are 32k–128k-ish; million-token regimes are not reported.

## Sources

- Paper: *The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache* — 2026, [arXiv 2612.40502](https://arxiv.org/abs/2612.40502).
- Paper (predecessor): *DeepSeek-V2 Technical Report* — DeepSeek, 2024 — introduces [MLA](../architectures/mla.md), the in-layer latent compression this method generalizes across layers.
