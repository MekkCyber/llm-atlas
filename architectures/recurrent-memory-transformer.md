# Recurrent-Memory Transformer (MeT)
*Depth — adding bounded recurrent memory to a transformer as a separate scaling axis from backbone width/depth.*

**TL;DR:** Context-length scaling in transformers either grows attention cost quadratically (dense) or compresses history lossily (sliding window, SSMs). MeT adds a **memory state** disjoint from backbone activations: a hierarchy of recurrent vectors, updated from spatial features, fed back through residual connections. A separate *memory width* sets capacity without touching backbone width or depth. Retained state is bounded as sequences grow. Built for video, but the factorization matters for long-context LLMs too.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md), [transformer-block.md](transformer-block.md)
**Related:** [multi-head-attention.md](multi-head-attention.md)

---

## What it is

A ViT-style transformer with a dedicated memory tensor $M$ of width $d_m$ (independent of backbone width $d$) and $L$ hierarchical levels. Each transformer block reads $M$, writes an update, and uses the updated state in a residual path parallel to the attention output. The state is *recurrent in time*: it carries information across frames or long-sequence chunks without appearing in the attention window.

Key design: $d_m$ is a free axis. Backbone width/depth are frozen; memory can be scaled up or down independently. Prior memory-augmented transformers coupled memory capacity to the backbone, so you couldn't scale one without the other.

## How it works

```
frame_t  ──▶  spatial encoder  ──▶  h_t
                                    │
                                    ├─▶ attention(h_t) ─┐
                                    │                    │
                       M_{t-1} ──▶ read + update  ──▶ M_t
                                    │                    │
                                    └─▶ gate(M_t) ──────┤
                                                         ▼
                                                      output_t
```

- **Hierarchy.** Memory has $L$ levels with different update frequencies — low levels update every step, high levels every $k$ steps. This mirrors the ViT depth hierarchy.
- **Updates.** New memory is a gated combination of old memory and a projection of current features. Writes are bounded in magnitude (via gating) so the state stays stable over long rollouts.
- **Residual coupling.** The memory output joins the backbone through a residual, so gradient flow is maintained.

## Why it matters

Reported wins (MeT-Large): +6.69 mAP on THUMOS14, +26.91 Top-1 on SSv2 over same-size ViTs at comparable params/FLOPs/GPU memory; 92.7% less persistent state and ~3.0× faster causal framewise inference than TRecViT-Large. For video, the pitch is direct: you don't need to grow the backbone to get more temporal context — grow $d_m$.

For LLMs, the structural lesson is the one SSMs made: recurrent state is cheap, scalable, and potentially more parameter-efficient than attention for long context. MeT argues further that *exposing* it as its own axis is what unlocks scaling.

## Gotchas & tricks

- Hierarchy level choice is sensitive: too few levels and you lose long-range info; too many and update cost adds up.
- Gating is load-bearing — ungated updates drift or wash out old content.
- For video, framewise causal inference wants the memory update on the critical path; fuse it with attention for throughput.
- The approach is complementary to SSMs/Mamba, not a replacement — one injects recurrence into the block, the other replaces attention.

## Sources

- Paper: Native Scalable Memory Models with Transformers — Ziyang Xu, Lucia Cascone, Aniello Castiglione, Michele Nappi, Wenyu Liu, Xinggang Wang — arXiv:2611.37432 — [AlphaXiv](https://www.alphaxiv.org/abs/2611.37432)
