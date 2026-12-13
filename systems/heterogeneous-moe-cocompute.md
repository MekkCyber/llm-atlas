# Heterogeneous MoE Co-compute
*Depth — splitting MoE execution across GPU and CPU so the host actively computes, rather than just holding offloaded weights.*

**TL;DR:** In large MoE models, GPU VRAM is the bottleneck but the host CPU and system RAM usually sit idle during offload. **Heterogeneous MoE co-compute** instead places some experts on the CPU and some on the GPU, schedules each forward/backward call so neither side blocks the other, and uses the freed VRAM for small adaptive modules (e.g. LoRA on experts). Introduced for fine-tuning in *KTransformers-FineTune* (2026).

**Prereqs:** [../architectures/_moe.md](../architectures/_moe.md), [../architectures/deepseek-moe.md](../architectures/deepseek-moe.md)
**Related:** [dualpipe.md](dualpipe.md), [../post-training/fine-tuning/README.md](../post-training/fine-tuning/README.md)

---

## What it is

Vanilla offload treats CPU memory as a passive swap: experts live in RAM and get copied to GPU when needed. Co-compute makes the CPU a first-class executor: certain experts are **pinned to CPU** and are evaluated there in parallel with GPU experts. A scheduler plans which experts activate on which device per batch, aiming to overlap PCIe transfers with compute on *both* sides.

The free VRAM saved by not hosting every expert on GPU is then spent on **LoRA Experts** — small low-rank adapters that sit on top of each expert and are trained during fine-tuning. Because they live in residual VRAM and reuse already-cached activations, their cost is near-zero but they improve convergence and final quality.

## How it works

Three coupled components:

1. **Layout-aware placement.** Experts are split between CPU and GPU based on activation statistics (how often each is routed to) and compute-vs-bandwidth cost. Hot experts stay on GPU; cold experts go to CPU.
2. **Schedule optimization.** For each MoE layer call, the scheduler issues GPU-expert kernels and CPU-expert kernels concurrently, with explicit dependencies between routing, gather, compute, and combine. The goal is to hide the PCIe gather/scatter under compute on the slower side.
3. **LoRA Experts in residual VRAM.** The VRAM saved by CPU-side expert storage hosts rank-r adapters per expert. Gradients flow only through the adapters during fine-tuning — base experts are frozen, so the cost of CPU-side experts is a single forward (no activation checkpoint needed for them).

## Why it matters

Fine-tuning frontier MoE models (DeepSeek-V3 scale, ~670B total) on a workstation or a single node is otherwise impossible: the expert set alone exceeds any affordable VRAM budget. Pure offload is slow because PCIe and CPU are passive. Co-compute makes the CPU earn its keep, and LoRA Experts recover most of the fine-tuning signal.

The pattern generalises beyond fine-tuning: any MoE workload with an imbalanced device profile — serving on a weak GPU plus strong CPU, mixed-cluster training, edge inference — can benefit from the same placement + schedule split.

## Gotchas & tricks

- Hot/cold expert balance drifts across training; re-measure routing stats and re-place periodically.
- The scheduler needs accurate kernel timing to overlap; measured, not assumed, cost models.
- LoRA Experts can specialise to drift *away* from the base expert if the base is frozen too long — periodic merge or warm restarts help.
- Not a win when all experts fit on one device: overhead of placement + co-compute exceeds the gain.

## Sources

- Paper: *KTransformers-FineTune: Beyond Offload with Layout-Aware and Schedule-Optimized Heterogeneous MoE Fine-Tuning* — Li et al., 2026 — [arXiv:2612.13730](https://arxiv.org/abs/2612.13730)
- Related system: KTransformers (base inference engine)
