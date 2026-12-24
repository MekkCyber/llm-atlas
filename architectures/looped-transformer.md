# Looped Transformer
*Depth — weight-shared recurrent application of a transformer block as test-time compute.*

**TL;DR:** Instead of stacking $L$ independent transformer blocks, stack $L' < L$ unique blocks and **reuse** them $r$ times in sequence. One checkpoint → variable depth at inference; extra loops become extra compute that acts on the problem's representation rather than its text.

**Prereqs:** [transformer-block](transformer-block.md), [attention](../fundamentals/attention.md)
**Related:** [long-cot-rl](../post-training/reasoning/long-cot-rl.md), [length-penalty](../post-training/reasoning/length-penalty.md)

---

## What it is

A **looped transformer** is a transformer whose blocks are grouped into a short unique sequence that is applied multiple times:

```
x  →  [block_1 … block_{L'}]  →  [block_1 … block_{L'}]  →  …  →  output
         (loop 1)                 (loop 2)                  (loop r)
```

Each loop adds compute (and often a small positional "loop embedding") without adding parameters. The number of loops $r$ can be set per inference call, so the same weights can serve a fast / cheap mode ($r$ small) and a slow / accurate mode ($r$ large).

This differs from standard **recurrent depth** proposals (Universal Transformer, ACT) only in details; the common thread is **weight sharing across depth**, treated as a knob, with modern work showing meaningful calibration gains per added loop.

## How it works

Three design axes:

- **Loop unit.** The simplest form reuses the entire stack. Richer forms loop only a middle block, keep an embedding-to-first-block and a last-block-to-logits as unique "entry" and "exit" layers, and loop the middle section.
- **Loop-depth embedding.** Concatenate or add a small learned embedding for the current loop index so the shared block can specialize behavior across loops. Without it, early and late loops are forced to do the same computation, and the model under-uses extra depth.
- **Early exit / halting.** Decide per-token or per-sequence whether more loops are needed (ACT-style ponder cost, learned halting head, or a verifier). Converts a fixed $r$ into dynamic test-time compute.

**Training.** Either fix $r$ throughout training (simplest), sample $r$ per step from a schedule to teach the model to work at variable depth, or progressively increase $r$ (curriculum). The 2026 Looping-calibration paper trains with a fixed $r$ and evaluates across values at inference.

**Inference.** Pick $r$ on a per-prompt or per-task basis. Loops are a *shared*-weight form of test-time compute, orthogonal to CoT length.

## Why it matters

- **Test-time compute at fixed parameter budget.** Loops add FLOPs without adding memory. Important on consumer hardware where you're parameter-bound before you're FLOP-bound.
- **Calibration, not just accuracy.** Recent evidence: more loops disproportionately improve confidence calibration (ECE, abstention) relative to raw accuracy — looping lets the model recognize uncertainty better, more so than it lets it solve more problems.
- **Complementary to CoT.** Loops operate in representation space before any token is emitted. For a problem whose hard part is reading the question, loops help more than more CoT tokens.
- **Deployment flexibility.** One model artifact spans latency/quality tiers via $r$, similar in spirit to [nested-moe](nested-moe.md) across memory budgets.

## Gotchas & tricks

- **Rank collapse.** Reusing the same block many times can push representations toward a fixed point. A small residual/normalization change per loop, or the loop-depth embedding, is usually needed past $r \approx 4$.
- **Loops are not free.** $2r$ loops roughly match the compute of a model $2\times$ as deep. The only savings are memory and checkpoint size.
- **Scaling-law regime is open.** For dense LMs, loops haven't yet convincingly matched doubling unique depth at frontier scale; the gains above show up most at small / medium scale and for calibration metrics.
- **Interacts with CoT budget.** If the model is also doing long CoT, naive looping compounds costs. Treat $r$ and CoT length as a joint compute budget.
- **Positional interactions.** Rotary / ALiBi position embeddings still apply inside attention per loop — be careful that each loop does not reset positions.

## Sources

- Paper: *Looping Can Improve LLM Self-Assessment* — 2026 — [arXiv:2612.36998](https://arxiv.org/abs/2612.36998) — the 2026 result tying loop depth to calibration.
- Paper: *Universal Transformers* — Dehghani et al., 2019 — foundational weight-shared recurrence with ACT.
- Paper: *Adaptive Computation Time for Recurrent Neural Networks* — Graves, 2016 — the halting primitive.
