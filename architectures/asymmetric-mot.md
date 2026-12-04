# Asymmetric Mixture-of-Transformers (A-MoT)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A **role-asymmetric** MoE variant for unified multimodal models: instead of symmetric experts that differ only in weights, A-MoT assigns **different-sized expert groups to different roles** (understanding vs generation) inside one shared pixel-space transformer. The router picks experts per token, but the expert pool is heterogeneous in shape. Introduced in WeGen2 (61B total / 7B active) to unify VLM understanding and image generation in a single model without separate backbones.

**Prereqs:** [_moe.md](./_moe.md), [deepseek-moe.md](./deepseek-moe.md), [aux-loss-free-balancing.md](./aux-loss-free-balancing.md)
**Related:** [capacity-factor.md](./capacity-factor.md) · [load-balancing-loss.md](./load-balancing-loss.md) · [../multimodal/_unified-multimodal-models.md](../multimodal/_unified-multimodal-models.md)

---

## What it is

Classical MoE assumes expert symmetry: every expert has the same architecture, same hidden size, and in principle could specialize in any direction. Load-balancing losses actively *push against* role specialization.

A-MoT inverts this for unified multimodal models. The expert pool is partitioned into **role groups** (understanding experts, generation experts, and sometimes shared experts). Each group has its own shape — e.g. generation experts might be wider to carry pixel-level detail, while understanding experts are narrower. The router routes a token through *at most one* role group's experts, though shared experts are used by every token.

## How it works

Given a token $x_t$ at a given modality / task context $c_t$:

```
role_mask  = c_t ∈ {understanding, generation}
router(x_t | role_mask) → top-K_r experts within role group
y_t  =  FFN_shared(x_t)  +  Σ  g_{i,t} · FFN_i(x_t)
                          i ∈ role-conditioned top-K
```

Key moves on top of standard MoE:
- **Role-conditioned router**: the role gate is deterministic from the input (e.g. image-generation vs. text-understanding header tokens control it).
- **Shape-heterogeneous experts**: generation experts can have larger intermediate dim than understanding experts.
- **Progressive Heterogeneous Training (PHT)**: a curriculum that trains role groups in stages so they don't collapse into each other — understanding-only first, generation-only next, joint last.

Standard MoE infrastructure (all-to-all shuffle, load-balancing loss) still applies within each role group independently.

## Why it matters

Fixes the main failure mode of **shared-backbone unified multimodal models**: generation and understanding compete for the same FFN capacity, and one of them loses. A-MoT gives them their own sub-networks while preserving the shared residual stream and shared routing substrate, so you keep the parameter-efficiency of MoE plus the modality-sharing of a unified model.

Reported in WeGen2: 61B total / 7B active, top-tier results on 11 generation and editing benchmarks, understanding capability preserved.

## Gotchas & tricks

- **Role-group collapse**: without PHT, generation experts can be dead-weight for most training, because text tokens dominate early. The staged curriculum fixes it.
- **Load balancing is per-group**: don't balance across role groups, that defeats the design. Within a group, standard aux-loss-free balancing works.
- **Shared experts** carry cross-modality transfer: dropping them hurts understanding because the model loses the "always-on" channel.
- **Routing stability**: role gate must be *task-level* (e.g. from a mode token), not learned per-token, or the model's output mode flickers mid-generation.

## Sources

- Paper: *WeGen2: Native Pixel-Space Modeling for Unified Multimodal Creation* — 2026 — [arXiv:2612.01618](https://arxiv.org/abs/2612.01618)
- Prior art on role-specialized experts: DeepSeekMoE fine-grained + shared experts.
