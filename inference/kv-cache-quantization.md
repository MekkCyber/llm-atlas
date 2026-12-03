# KV-Cache Quantization
*Depth — store the attention KV cache in low-bit formats to cut decode-time memory bandwidth, with a focus on making INT4 KV decode actually beat FP8 on Hopper.*

**TL;DR:** During decode, LLMs are memory-bandwidth bound: every new token streams the whole KV cache off HBM. Quantizing the KV cache from FP16/BF16 down to FP8 or INT4 shrinks the stream by 2× or 4×, which translates directly to decode-token-per-second — *if* the dequant-fused attention kernel is written well. On Hopper (H100/H200), with no FP4 tensor cores, naive INT4 KV is slower than FP8. The fix is to stay in INT4 for storage, dequantize in registers on-chip, and still feed FP8/BF16 matmul into the tensor cores.

**Prereqs:** [../quantization/_number-formats.md](../quantization/_number-formats.md), [../quantization/fp8.md](../quantization/fp8.md), [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [README.md](./README.md) · [../architectures/mla.md](../architectures/mla.md)

---

## What it is

The KV cache stores, for every past token at every layer, two tensors (K and V) that attention reads during the decode of every subsequent token. For long contexts, the KV cache is 10–100× the size of the model weights streamed per token. Shrinking it is the single biggest lever for decode throughput and max-batch-size.

KV-cache quantization replaces FP16/BF16 storage with a low-bit format:
- **FP8 KV** — straightforward on Hopper, uses FP8 tensor cores for the attention matmul.
- **INT4 KV** — 2× smaller than FP8, but no native INT4 matmul on Hopper; naive implementations are slower than FP8 because the dequant cost on-chip overwhelms the bandwidth savings.

## How it works

The right shape for INT4 KV decode on Hopper:

1. **Storage.** K and V stored as INT4 with per-head/per-tile scales (and sometimes zeros). Scales/zeros are small — negligible overhead.
2. **Load.** Decode kernel streams INT4 tiles from HBM into SMEM/registers. The bandwidth win over FP8 is real here (half the bytes).
3. **Dequant fused into attention.** Dequant K and V to FP8 (or BF16) in registers, *without* round-tripping to SMEM. This is the critical step: a dequant that writes to SMEM and reloads saturates the SMEM bandwidth and gives back the HBM savings.
4. **Matmul in FP8/BF16.** Tensor cores run the attention matmul in a supported format. No FP4 hardware needed.
5. **Softmax, output.** Standard, in BF16 or FP32 accumulator.

Scale granularity matters: per-head scales are a good balance; per-group (tiled) scales can recover accuracy on pathological cases at a small compute cost.

## Why it matters

- **Decode cost on long context is the single dominant serving cost today.** Cutting KV footprint 2× or 4× lets you serve 2–4× more concurrent sessions on the same GPU.
- **Hopper fleets stay useful.** Conventional wisdom has been "you need FP4 hardware (Blackwell) to go sub-FP8." A good INT4-KV kernel is an existence proof against that, extending the decode life of H100/H200 clusters.
- **Compounds with MLA / GQA.** Attention variants that shrink the KV geometry ([mla.md](../architectures/mla.md), GQA) and KV quantization compose. Quantize *after* choosing the KV geometry.

## Gotchas & tricks

- **INT4 KV can hurt quality on very long contexts.** Per-head scales may be insufficient when the KV distribution drifts across the sequence. Tiled scales help; outlier-aware quantization (keeping the top channels in FP8) is the standard escape hatch.
- **Prefill vs decode.** Prefill is compute-bound; KV quantization helps less. Most benefit is in the decode phase.
- **Kernel scheduling is the whole game.** The naive INT4 → BF16 → matmul → output pattern leaves most of the bandwidth win on the floor. Fused dequant-in-registers is what makes INT4 KV actually win over FP8.
- **Separate quantization for K and V.** V can often go lower than K without quality loss. Some stacks quantize K at FP8 and V at INT4 as a hybrid; this is Pareto for most workloads.
- **Rotation / Hadamard pre-processing.** As in weight quantization, rotating K/V with a Hadamard matrix before quantization spreads outliers and improves INT4 accuracy at a small compute cost.
- **Blackwell changes the math.** With native FP4, the "INT4-faster-than-FP8" argument on Hopper no longer applies; FP4 KV + FP4 matmul wins. The Hopper recipe is the interim design point.

## Sources

- Paper: *Fast 4-bit KV-Cache Decoding on Hopper GPUs Without FP4 Hardware* — J. Zhang, Northeastern University, 2026, arXiv 2611.30027.
- Related: [../quantization/_number-formats.md](../quantization/_number-formats.md), [../quantization/fp8.md](../quantization/fp8.md).
