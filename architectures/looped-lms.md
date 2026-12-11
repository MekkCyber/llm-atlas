# Looped Language Models
*Depth — weight-tied recurrent-depth language models (MiMiMo recipe).*

**TL;DR:** A looped language model executes a block of transformer layers **more than once with shared weights**. Scaling this idea to a 700B-parameter MoE ("MiMiMo", built on HySparse2) and comparing three looping variants, the authors find that sharing *only the experts* between passes is the strongest design: adding **0.74% parameters** matches the quality of depth-upcycling that adds **38%**, on agentic benchmarks.

**Prereqs:** [transformer-block](./transformer-block.md), [_moe](./_moe.md)
**Related:** [deepseek-moe](./deepseek-moe.md), [mixloop](../inference/mixloop.md)

---

## What it is

A class of architecture in which part of the model is **structurally reused**: the same block is applied `N` times during a forward pass, with the number of passes either fixed at train time, selected per-token, or selected per-request. The goal is to decouple **effective depth** (how much computation a hard token gets) from **parameter count**.

## How it works

The MiMiMo paper compares three looped designs for a MoE:

1. **Full-block sharing** — identical attention + routing + experts applied twice.
2. **Attention + routing shared, separate experts** — each pass uses its own expert bank.
3. **Expert-only sharing** — attention and routing specialize per pass; only the expert blocks (the largest parameter mass) are tied across passes.

Variant 3 wins. The intuition: experts hold most of the parameters, so reusing them is where the compression lives; attention and routing are small and benefit from specializing to "pass 1" vs "pass 2" roles.

Training notes from the paper:
- Built on **HySparse2** as the MoE backbone (fine-grained experts, aux-loss-free balancing).
- Loop is 2 passes; the paper stays shallow but notes the design extends.
- Training mix is standard for a 700B-MoE pre-training run; no special data recipe needed.

## Why it matters

- **Params ↑ 0.74% matches a 38%-param depth upcycle** on three agentic benchmarks — a huge efficiency win.
- **Repeated-data generalization.** MiMiMo generalizes better than non-looped baselines on repeated training data despite higher training loss — suggesting the loop acts as a kind of implicit regularizer against memorization.
- **11–36% fewer tokens per rollout** on agentic tasks for the same or better success rate, meaning loop depth is a cheap substitute for reasoning length.
- Pairs with **MixLoop** (`../inference/mixloop.md`) on the serving side for per-request depth selection.

## Gotchas & tricks

- Weight-tying across passes needs careful optimizer accounting (the same parameter gets gradients from multiple passes); the paper uses standard scaling.
- Expert-only sharing requires that attention and routing capacity be sized for the *effective* depth, or they bottleneck the loop.
- At loop depth > 2 the paper doesn't publish numbers; scaling further is an open question.
- A looped-MoE's expert prefetching is strictly harder — see `expert-routing-predictability.md`.

## Sources

- Paper: *Scaling Looped Language Models: Regularization and Efficiency in Depth* — Zeng et al. (Xiaomi, SJTU LUMIA Lab), 2026 — [arXiv:2612.13385](https://arxiv.org/abs/2612.13385)
