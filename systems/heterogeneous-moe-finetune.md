# Heterogeneous MoE Fine-Tuning
*Depth — fine-tuning trillion-parameter MoE models on a single workstation via GPU-CPU co-compute.*

**TL;DR:** Classic "offload" strategies swap MoE expert weights between GPU and CPU on demand, serializing the two devices. Heterogeneous MoE fine-tuning instead runs the two in **parallel**: the CPU computes expert operations on weights it holds, the GPU computes everything else, and a layout-aware scheduler keeps both busy. This lets a single consumer-GPU + big-RAM workstation fine-tune 671B-parameter MoE models at useful throughput.

**Prereqs:** [_moe](../architectures/_moe.md), [deepseek-moe](../architectures/deepseek-moe.md)
**Related:** [dualpipe](dualpipe.md), [fp8-training](../pre-training/fp8-training.md)

---

## What it is

A training system for sparse MoE models (DeepSeek-V3, Mixtral-style) that splits the forward and backward passes across devices by **model component**, not by data. GPU runs: attention, routing, dense layers, the subset of experts whose weights fit in HBM. CPU runs: the rest of the experts, using SIMD/AMX kernels on its own RAM-resident weights. Activations and gradients flow between devices once per layer, not once per expert.

The three building blocks (as in KTransformers-FineTune):

- **Layout-aware memory engine** — keeps hot experts in a contiguous HBM slab, cold experts in a NUMA-contiguous CPU buffer, so transfers are large and few.
- **Skew-tolerant scheduling** — tolerates uneven expert load (some tokens route to overfull experts) by letting the CPU share spillover from the GPU without blocking.
- **LoRA Experts** — low-rank adapters attached to each expert, sized to fit the leftover HBM budget. Only the adapter weights train; the base expert weights stay frozen on whichever device holds them.

## How it works

For each MoE layer:

1. Attention and router run on GPU.
2. The router emits per-token expert assignments. Tokens going to **GPU-resident experts** compute immediately on GPU. Tokens going to **CPU-resident experts** are packed into a contiguous batch and sent to CPU.
3. GPU and CPU execute their expert workloads **concurrently** — the scheduler issues them as separate streams.
4. Outputs merge and feed the next layer.
5. Backward pass symmetric; LoRA adapter gradients accumulate locally per device.

Key enablers: expert routing is sparse enough that most experts rarely fire — their weights can live on CPU with little latency cost; AMX-class CPU int8 throughput is competitive with GPU HBM-bound ops for small expert MLPs.

## Why it matters

Fine-tuning a trillion-parameter MoE has, until now, required a multi-H100 or H200 node — closed off to anyone outside large labs. A workstation recipe (one consumer GPU + a large-RAM server board) makes private, on-prem fine-tuning of frontier open-source models realistic. Reported numbers: 4.0×–16.1× the throughput of offload-only baselines, and 2K-context fine-tuning of DeepSeek 671B using ~10 GB of GPU VRAM.

## Gotchas & tricks

- **CPU memory bandwidth is the bottleneck.** DDR5 + AMX works; older CPU/RAM combos stall waiting for weights, and the GPU sits idle.
- **Router skew destroys throughput.** A hot expert that most tokens want creates a device-level bubble regardless of how clever the scheduler is. Load-balancing losses (training-time) help, but inference-only workloads with skewed input distributions still pay.
- **NUMA matters.** Pinning expert buffers to the NUMA node closest to the PCIe root complex hitting the GPU is worth 20%+ throughput.
- **Precision mismatch.** CPU AMX tops out at bf16 / int8; GPU runs at fp16 / bf16. Keep casts explicit to avoid silent precision drift.
- **Checkpointing is painful.** Shard checkpoints by device to avoid round-tripping cold expert weights through HBM at save time.

## Sources

- Paper: *KTransformers-FineTune: Beyond Offload with Layout-Aware and Schedule-Optimized Heterogeneous MoE Fine-Tuning* — KVCache.ai, 2026 — arXiv:2612.13730.
- Code: KTransformers repository on GitHub.
- Prior art: ZeRO-Offload, PowerInfer, Hetero-ZeRO.
