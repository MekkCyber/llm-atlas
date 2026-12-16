# RAM-Centric Training
*Depth — DRAM-first training engine architecture pioneered by NexTron, HBM holds only the working set.*

**TL;DR:** Classical training engines pin model state (weights, gradients, optimizer moments) in GPU HBM and stream activations. RAM-centric training flips this: *persistent model state lives in host DRAM*, and HBM holds only the computation's working set for the current micro-batch. A runtime overlaps DRAM↔HBM traffic with GPU math so throughput stays high while per-GPU model capacity rises by an order of magnitude. NexTron demonstrates **54.9% BF16 MFU** across 14 models up to 2.8T parameters and **1.13–6.6× per-GPU throughput of Megatron Bridge**.

**Prereqs:** [dualpipe.md](dualpipe.md), [../architectures/_moe.md](../architectures/_moe.md)
**Related:** [../pre-training/fp8-training.md](../pre-training/fp8-training.md), [../post-training/grpo.md](../post-training/grpo.md), [partial-rollouts.md](partial-rollouts.md)

---

## What it is

A training-engine architecture that decouples *model scale* from *HBM capacity*. In a Megatron/ZeRO-3 style stack, the usable model size is bounded by HBM-per-GPU × GPU count minus activation headroom. In a RAM-centric stack, the bound is set by host RAM across the cluster; HBM is a scratchpad for the active shard. Enables single-node training of models that otherwise require dozens of nodes, or vastly larger models at the same node count.

## How it works

Three structural moves:

1. **Persistent state in host DRAM.** All weight shards, optimizer moments, and gradient buffers live in RAM; only the shard needed for the current forward/backward step is pulled into HBM. This generalizes ZeRO-Infinity-style offload but makes it the *primary* path rather than a fallback.
2. **Working-set scheduling.** A runtime plans which parameters/activations need to be HBM-resident at each micro-step. Pulls are overlapped with the previous step's compute via async copies; the cross-link (PCIe or NVLink-to-NVSwitch host paths) is treated as a pipeline stage.
3. **Hardware-agnostic abstraction.** The same engine runs on NVIDIA H100/H200 and AMD MI325X with no code changes; MFU on MI325X is reported at 45.6%, 4.44× ROCm+Megatron, and 1.22–1.67× NexTron's own H200 numbers.

Because HBM pressure drops dramatically, downstream knobs loosen: larger micro-batches become feasible (better matmul utilization), less activation recomputation is needed (lower compute waste), and context length can scale into the millions — NexTron reports **full-parameter training of a 2.8T Kimi-K3.1-Pro at 1M-token context**.

## Why it matters

The HBM wall has been the dominant constraint on open training for two years. Expert-parallel MoE, long-context pretraining, and online RL all strain HBM budgets simultaneously. RAM-centric training relaxes that wall at the cost of a harder scheduling problem — and commodity DRAM is dense and cheap relative to HBM. If NexTron-class numbers reproduce broadly, the open community gets access to model sizes previously limited to frontier labs with large HBM budgets, and online-RL throughput (GRPO iterations with vLLM rollouts) improves 1.3–3.3× against veRL/Miles.

## Gotchas & tricks

- **Host↔device bandwidth is the new bottleneck.** On servers with slow CPU↔GPU links, the overlap window shrinks and MFU drops. PCIe gen 5 / NVLink-C2C class interconnects are the enabling hardware.
- **Scheduler quality dominates.** A naive pull-as-needed scheduler stalls on every step. The reported MFU depends on tight working-set prediction and prefetching tuned to each model topology.
- **Not a free lunch for pure dense pretraining.** Dense models that already fit in HBM gain less; the big wins are MoE (expert state is huge), long-context (activations dominate), and RL (rollout engines compete with training for HBM).
- **DRAM failure handling.** Checkpointing from DRAM-resident state needs a different strategy than from HBM-resident; aggressive async checkpoints to disk become necessary.

## Sources

- Paper: *NexTron: Next-Generation Training Engine for Frontier Models* — Yuan, Li, Zhang (Physion Labs), 2026 — [arXiv:2612.20313](https://arxiv.org/abs/2612.20313)
- Related: ZeRO-Infinity offloading (prior art on DRAM/NVMe offload, used as a fallback rather than primary path).
