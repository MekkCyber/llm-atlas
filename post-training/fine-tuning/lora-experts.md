# LoRA Experts

*Depth — per-expert LoRA adapters that spend residual GPU VRAM to accelerate fine-tuning of heterogeneous MoE models.*

**TL;DR:** In heterogeneous (GPU-CPU) MoE fine-tuning, experts live on the host while the shared parts live on the GPU; whatever GPU VRAM is left over after the shared parts is usually idle. **LoRA Experts** put a small LoRA adapter *on each CPU-resident expert* and keep the adapter's forward/backward on the GPU. That turns the leftover VRAM into convergence-boosting capacity without changing where the big expert matrices live. Introduced in **KT-FT** (KTransformers-FineTune), which demonstrates it on DeepSeek-class 671B MoE models.

**Prereqs:** [../_post-training.md](../_post-training.md), [../../architectures/_moe.md](../../architectures/_moe.md)
**Related:** [README.md](README.md) · [../../architectures/deepseek-moe.md](../../architectures/deepseek-moe.md) · [../../quantization/fp8.md](../../quantization/fp8.md)

---

## What it is

Standard fine-tuning of a trillion-parameter MoE on a single node uses **offloading**: each layer's expert tensors sit on CPU memory, get paged to the GPU on demand, compute, and page out. The GPU is bottlenecked by PCIe bandwidth and by repacking between CPU-friendly and GPU-friendly tensor layouts.

KT-FT replaces this pattern with **co-compute**: the CPU runs the expert matmuls itself, in its own native format, and the GPU runs the shared attention / routing / shared-expert components. Under this split, GPU VRAM has a surplus — the big expert matrices are no longer paged in. LoRA Experts spend that surplus on **per-expert low-rank adapters** $A_i, B_i$ of rank $r$, trained on the GPU while the base experts stay frozen on the CPU.

## How it works

For each expert $i$ with CPU-resident weights $W_i \in \mathbb{R}^{d \times d}$, define a GPU-resident adapter

$$
W_i' x = W_i x + B_i (A_i x), \quad A_i \in \mathbb{R}^{r \times d},\; B_i \in \mathbb{R}^{d \times r}, \quad r \ll d
$$

Forward pass of a selected expert on token $t$:

1. Route $t$ to expert $i$ (routing happens on GPU as usual).
2. **CPU** computes $y_{\text{base}} = W_i x_t$ with its native layout — **no repack**.
3. **GPU** computes $y_{\text{lora}} = B_i (A_i x_t)$ in parallel with the CPU matmul.
4. Sum $y_{\text{base}} + y_{\text{lora}}$ at the GPU boundary; continue the forward.

Backward pass updates only $A_i, B_i$. $W_i$ never moves and never updates. GPU–CPU bandwidth is spent on the activations $x_t$ (small), not on the weights (huge).

A **skew-tolerant scheduler** keeps the CPU side busy when routing concentrates on a few experts: it batches incoming tokens per expert, pipelines CPU matmuls across layers, and lets the GPU LoRA path get ahead without stalling.

## Why it matters

- Converts "unused VRAM" into measurable quality gains: KT-FT reports **4.0–16.1×** fine-tuning throughput over prior offloading systems, and shows fine-tuning **DeepSeek 671B in BF16 at 2K context on just 10 GB GPU VRAM + host CPU**.
- Preserves the privacy-preserving on-prem story of trillion-parameter MoE fine-tuning: no cloud, no weight exfiltration, commodity node.
- Scales to **128K-context** fine-tuning without OOMs — the memory/compute budget stays dominated by activations on the CPU side.

## Gotchas & tricks

- **Choose $r$ per-expert, not globally.** Hot experts get larger $r$; rarely-routed experts can live with $r=8$ or less. Uniform rank wastes VRAM on tail experts.
- **Adapter init matters.** $B_i = 0$ at init (standard LoRA practice) keeps the frozen-base behaviour exactly, so training starts from the pre-FT checkpoint. $A_i$ Kaiming-init.
- **Routing is still the base model's.** LoRA Experts only adjust *what an expert does when selected*. If the router is wrong for your task, LoRA Experts can't fix that; you'd need to unfreeze the router (and pay for it).
- **Checkpoints are tiny.** Only the $A_i, B_i$ are trainable; serialized adapters are a few GB even for 671B bases.
- **Composes with quantization.** The CPU-resident $W_i$ can be INT8/FP8 without losing LoRA-adapter precision; the GPU-side adapters stay BF16.
- **Not a free lunch under tight GPU budgets.** With insufficient VRAM for the adapters, you're back to pure base fine-tuning or offload-only — KT-FT's benefit comes from the "leftover VRAM" regime.

## Sources

- Paper: *KTransformers-FineTune: Beyond Offload with Layout-Aware and Schedule-Optimized Heterogeneous MoE Fine-Tuning* — Li et al., KVCache.ai, 2026 — [arXiv:2612.13730](https://arxiv.org/abs/2612.13730).
- Paper: *LoRA: Low-Rank Adaptation of Large Language Models* — Hu et al., 2021 — the adapter mechanism LoRA Experts composes with.
