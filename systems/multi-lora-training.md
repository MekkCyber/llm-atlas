# Multi-LoRA Training (MintZero)
*Depth — collective-communication-free training of many LoRA adapters on a shared frozen base.*

**TL;DR:** MintZero trains hundreds of LoRA adapters concurrently over one shared, frozen base model across multiple GPUs **without any collective communication**. GPUs read frozen base weights on demand, offload adapter gradients to host memory, and the optimizer updates adapters asynchronously on CPU. An online scheduler packs requests and steals queued work for idle GPUs, reaching 98.2% active GPU utilization under bursty arrivals.

**Prereqs:** [lora](../post-training/fine-tuning/lora.md), [dualpipe](./dualpipe.md)
**Related:** [ray](./ray.md), [fp8-training](../pre-training/fp8-training.md)

---

## What it is

A training system aimed squarely at the **multi-tenant LoRA** workload: N users (or N tasks) each training their own adapter on top of the same frozen base, in parallel, on a shared GPU cluster. Prior stacks (FSDP, pipeline parallelism, sharded data parallelism) stall on synchronization barriers and uneven request lengths.

## How it works

- **Frozen base weights** are kept quantized/resident and read on demand — no need to shard them identically across GPUs.
- **Adapter gradients are small** (because ranks are small) and are offloaded to host memory after the backward pass.
- **Optimizer runs on CPU, asynchronously.** AdamW moments for a single adapter are tiny; CPU can keep up with the arrival rate.
- **No collectives.** Each GPU runs its own forward/backward independently; there is no all-reduce, no all-gather, no barrier across GPUs.
- **Online scheduler + work-stealing.** Requests are packed across active LoRA sessions; idle GPUs steal pending work from queues.

## Why it matters

- Pipeline parallelism and FSDP were designed for one big training job; neither fits "1000 small LoRA jobs sharing one base." Both waste GPU time at sync points.
- MintZero reports:
  - **1.90×** over FSDP2 at one sample per GPU per request.
  - **5.58×** when requests have fewer samples than GPUs.
  - **98.2%** active GPU utilization under bursty arrival.
- Makes per-user fine-tuning platforms (per-customer / per-prompt adapters) economically defensible against single-tenant SFT stacks.

## Gotchas & tricks

- Only works when base weights fit in each GPU's memory (or in a fast tier reachable without collectives). For 400B+ bases this breaks down — you reintroduce sharding and thus collectives.
- CPU optimizer scales only as long as adapter count × rank fits the host side's bandwidth; very high rank or thousands of concurrent adapters re-saturate the CPU.
- Not a replacement for FSDP for *single*-adapter training; the asynchrony is overhead there.

## Sources

- Paper: *Multi-LoRA Training: Synchronization Is All Devices Don't Need* — Yang et al., 2026 — [arXiv:2612.15016](https://arxiv.org/abs/2612.15016)
