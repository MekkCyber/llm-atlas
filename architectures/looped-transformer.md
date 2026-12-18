# Looped Transformer
*Depth — recurrent-depth models that apply a shared Transformer block multiple times per token.*

**TL;DR:** A looped transformer applies the same stack of Transformer layers *N* times to each token, sharing all parameters across loop iterations. It is cheaper than scaling depth (parameters stay fixed) and has been proposed as a way to buy extra compute at inference without more weights. Recent analysis shows loops do *not* generally act as discrete reasoning steps — later loops mostly refine existing predictions, and at matched compute explicit chain-of-thought beats extra loops.

**Prereqs:** [transformer-block.md](transformer-block.md), [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md), [../inference/README.md](../inference/README.md), [multi-head-attention.md](multi-head-attention.md)

---

## What it is

A Transformer whose per-token forward pass reuses the same block weights multiple times in sequence. In contrast to a vanilla Transformer with *L* independent layers, a looped model has (roughly) *L / N* unique layers applied *N* times each — far fewer parameters at the same FLOP budget. The number of loops can be set at training time (fixed loop count) or varied at inference (adaptive-compute).

## How it works

For each forward pass:

```
h = embed(x)
for t in range(N):            # N shared iterations
    h = transformer_block(h)  # same weights every t
logits = unembed(h)
```

Variants include a per-iteration residual gate, a "halt" head that lets the model stop early, and cross-loop KV sharing (since the keys and values only depend on the block weights, not on `t`, they can be reused across loops in long-context inference).

Compute-matched analysis compares a looped model with *N* loops to (a) a wider non-looped model with the same parameters-per-step, and (b) the same looped model running with a longer chain-of-thought at matched total FLOPs.

## Why it matters

- **Parameter efficiency.** Great if memory, not compute, is the limit (edge devices, distillation).
- **Adaptive compute.** A halt head gives different tokens different amounts of computation.
- **Cross-loop KV sharing.** Serving optimisation: KV cache can be shared across iterations, a real wall-clock win.
- **Early-loop speculation.** Decoding from the first few loops as a draft, then verifying with the full loop count, is a clean form of self-speculative decoding.

Loops are *not* a free reasoning trick, though — explicit CoT tokens dominate at matched compute. Treat loops as a parameter-efficiency axis, not a replacement for scaled reasoning length.

## Gotchas & tricks

- Later loops refine, they do not re-reason — accuracy gains saturate near the training-time loop count. Pushing *N* past training rarely helps.
- Chain-of-thought improves accuracy more than adding loops at matched FLOPs. Budget reasoning length, not loop count.
- KV sharing across loops is a real serving win — easy to miss in papers that only report training.
- Early-loop speculative decoding gives throughput without changing output distribution, since the full-loop pass is the verifier.
- Training a looped model from scratch is tricky; many works initialise from a non-looped checkpoint and gradually tie weights.

## Sources

- Paper: *Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models* — Zhu, Jin, Huang, You, 2026 — [arXiv:2612.25599](https://arxiv.org/abs/2612.25599) (the analysis paper that grounds the "loops refine, not re-reason" story)
- Prior art: looped / recurrent-depth transformers have appeared under several names (Universal Transformer, ALBERT-style weight sharing, deep-but-shared variants).
