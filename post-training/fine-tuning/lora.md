# LoRA (Low-Rank Adaptation)
*Depth — parameter-efficient fine-tuning via trainable low-rank matrices.*

**TL;DR:** LoRA freezes the base model and inserts a pair of trainable low-rank matrices `A` (d×r) and `B` (r×d) in parallel with selected weight matrices, so that `W' = W + (BA) * (α/r)`. Only `A` and `B` are optimized, typically 0.1–1% of the base parameter count, yet the resulting adapter captures most of the task-specific signal of full fine-tuning.

**Prereqs:** [attention](../../fundamentals/attention.md), [post-training/_post-training.md](../_post-training.md)
**Related:** [fp8-training](../../pre-training/fp8-training.md), [fp8](../../quantization/fp8.md)

---

## What it is

A parameter-efficient fine-tuning (PEFT) method. Instead of updating the full weight matrix `W ∈ R^{d×d}`, LoRA learns a low-rank *delta* `ΔW = BA` where `A ∈ R^{r×d}` and `B ∈ R^{d×r}`, with `r ≪ d`. `A` is initialized Gaussian, `B` is initialized to zero, so the adapter starts as a no-op. At inference the delta can either be kept separate (runtime overhead, but hot-swappable) or merged into `W` (zero overhead, but no longer swappable).

## How it works

For a forward pass through an adapted linear layer:

```
y = Wx + (α/r) · BAx
```

- `W` stays frozen; gradients flow only through `A` and `B`.
- `α` is a scaling knob, usually set equal to `r` or `2r`; it decouples "rank" from "learning rate magnitude."
- Applied selectively — the classic choice is the attention projections `W_q, W_v`, often expanded to all four of `{q,k,v,o}` and the MLP projections.
- Optimizer state (AdamW moments) is only kept for `A` and `B`, so memory shrinks ~proportionally to the parameter count.

QLoRA composes this with 4-bit NF4 quantization of the base weights, pushing memory further by keeping the frozen `W` in a quantized format.

## Why it matters

- Fine-tuning a 70B model with full SFT needs hundreds of GB of optimizer state; LoRA fits in a single node.
- Adapters are **composable and hot-swappable** — a single base model can serve N tenants by swapping adapter weights per request (the serving pattern paper #13 [MixLoop] extends to depth-specific adapters).
- Multi-tenant fine-tuning platforms (per-user fine-tunes, per-task adapters) are economically viable only because LoRA/QLoRA exist.

## Gotchas & tricks

- **Rank matters less than you think.** r = 8 or r = 16 is usually enough; large r rarely beats small r + more data.
- **Pick the right layers.** Adapting only `W_q, W_v` is a lossy default; adapting MLPs too helps for reasoning tasks.
- **Scaling factor confusion.** The `α/r` factor is why bumping `r` without bumping `α` quietly changes effective learning rate.
- **Merging is not free.** Once merged, you can't swap; multi-tenant servers must keep adapters separate and pay the per-request matmul cost.
- **Collective-communication cost dominates multi-adapter training** — see MintZero (systems/multi-lora-training.md) for the async-CPU-optimizer workaround.

## Sources

- Paper: *LoRA: Low-Rank Adaptation of Large Language Models* — Hu et al., 2021 — [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Paper: *QLoRA: Efficient Finetuning of Quantized LLMs* — Dettmers et al., 2023 — [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- Paper: *Multi-LoRA Training: Synchronization Is All Devices Don't Need* — Yang et al., 2026 — [arXiv:2612.15016](https://arxiv.org/abs/2612.15016)
