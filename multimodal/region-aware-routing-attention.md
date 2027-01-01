# Region-Aware Routing Attention (PreciseGen-style)

*Depth — parameter-free attention routing that confines each object caption to its planned bounding box during unified-MLLM generation.*

**TL;DR:** Precise placement and editing in unified multimodal models (one model that both understands *and* generates) has lagged specialized pipelines. Region-Aware Routing Attention is a parameter-free fix: after the understanding tower emits an object-level plan (bounding boxes + captions), the generation tower restricts each object caption's attention to visual tokens inside its box only. Paired with **Boundary-Aligned RoPE**, which refines positional alignment at box edges, it produces precise instance-level generation and editing without adding parameters.

**Prereqs:** [../fundamentals/rope.md](../fundamentals/rope.md), [../architectures/multi-head-attention.md](../architectures/multi-head-attention.md)
**Related:** [README.md](./README.md)

---

## What it is

A "unified multimodal model" uses one backbone for both image→text (understanding) and text→image (generation). When asked to place multiple objects precisely ("put a red cube *on top of* the blue sphere"), these models tend to blur the captions together because attention is global — every caption token attends to every visual token.

PreciseGen's idea: since the understanding branch can plan *where* each object goes, use that plan to **route** attention in the generation branch. Each object caption only attends to the visual tokens inside its assigned bounding box. No new parameters, no extra model.

## How it works

Plan-and-Execute:

1. **Plan.** The understanding tower emits an object-level plan: a set of $(\text{box}_i, \text{caption}_i)$ pairs.
2. **Execute.** During generation, construct an attention mask such that for each caption token belonging to object $i$:
   - attention to visual tokens **inside** $\text{box}_i$ is allowed;
   - attention to visual tokens outside $\text{box}_i$ is masked out.
3. **Boundary-Aligned RoPE.** At box edges, standard RoPE phases can produce ambiguous positional signals. Boundary-Aligned RoPE adjusts the phase at the edge tokens so that inside-box alignment is tighter without affecting the rest of the image.

The whole routing + edge-RoPE pair has zero extra learnable parameters — both are deterministic functions of the plan.

## Why it matters

- **No parameter cost.** Adopting this on an existing unified model means a training run, not a new architecture.
- **Plan reuse.** The plan comes from the same model's understanding branch — the controller and the generator share weights.
- **Editing too.** The same routing works for edit operations: change the caption for box $i$ and re-run generation conditioned on the rest.
- Paired with **PreciseGen360K**, a dataset with instance-level boxes and captions, the technique improves precise-instance placement and edit fidelity on standard unified-MLLM evals.

## Gotchas & tricks

- Routing is only as good as the plan. If the understanding branch mis-places a box, the generation branch confidently produces the wrong thing in the wrong place.
- The mask is soft in practice — fully hard masking at box edges can produce visible seams; the paper uses a short transition region.
- Boundary-Aligned RoPE is a minor RoPE tweak but its ablation is nontrivial — dropping it visibly hurts edge alignment.
- Works best when boxes are axis-aligned and disjoint; heavily overlapping plans degrade gracefully but not by much.

## Sources

- Paper: *PreciseGen: Enabling Precise Image Generation and Editing in Unified Multimodal Models* — Luo, Zhao, Chen et al., MMLab CUHK / Adobe Research / CPII, 2026 — [arXiv:2612.47191](https://arxiv.org/abs/2612.47191)
