# Level of Detail (LoD) Attention

*Depth — attention that allocates per-key precision instead of dropping keys.*

**TL;DR:** Most sparse-attention schemes save compute by **removing** keys (top-$k$ selection, blockification). LoD Attention keeps every key but **lowers precision on the ones that matter less**, like a mip-map allocates texture resolution. The result is dense but variable-precision attention: no hard cutoff error, graceful degradation on the long tail, and a compute profile matched to hardware's native support for low-precision ops.

**Prereqs:** [attention](../fundamentals/attention.md), [multi-head-attention](multi-head-attention.md)
**Related:** [_sparse-attention](_sparse-attention.md), [../quantization/_number-formats](../quantization/_number-formats.md)

---

## What it is

For each query, LoD computes an importance score over the keys (as sparse attention does) but, instead of using it to **select** a subset, uses it to **assign a precision level** to each key. Keys with high importance are attended to at full precision; mid-importance keys are attended to in lower precision (e.g. FP8 → INT4); low-importance keys are attended to at the coarsest level the hardware supports. The attention sum is still over *all* keys — nothing is dropped.

## How it works

Conceptually:

1. **Score** keys per query (same step sparse attention uses for top-$k$).
2. **Bucket** keys into $L$ precision tiers by score (e.g. 4 tiers).
3. **Attend per tier** using the tier's native kernel (FP16, FP8, INT4, …).
4. **Combine** the tier outputs; the softmax normalization is global.

Because every key still contributes, there's no explicit "skipped" set — the long-tail signal is preserved, just at lower precision. The compute budget is determined by the tier assignment: a schedule with 80% keys at the coarsest tier and 20% at full precision ends up at a similar FLOP cost to a 20% top-$k$ sparse attention, but without the hard cutoff.

## Why it matters

- **Fixes sparsity's worst failure mode.** Sparse attention's errors concentrate on *missed-but-important* keys — the model's score-ranker is wrong on a rare key, and that key is dropped entirely. LoD degrades such keys to lower precision instead of to zero, keeping some signal.
- **Aligns with hardware reality.** Modern accelerators have fast INT4/FP8 paths. Reframing "which keys to skip" as "which keys to quantize harder" trades a kernel the GPU is bad at (irregular gather) for a kernel the GPU is already good at (mixed-precision matmul).
- **Composes with sparse attention.** You can still *drop* the far-lowest-importance keys. LoD is a softer default; sparsity is the hard cutoff.

## Gotchas & tricks

- **Scoring cost must stay small.** The score step is what sparse attention pays once; LoD pays it the same way, so the ranker has to be cheap (low-rank / low-precision projection, or reuse of previous-layer scores).
- **Tier count sweet spot is 3–4.** More tiers means more kernels and more boundary accounting, with diminishing quality gains past four.
- **Precision floor is a quality knob, not free.** The coarsest tier's precision determines long-tail error. If you push it to INT2 or binary, the "no-drop" property degenerates into "effectively dropped" on those keys.
- **Softmax normalization is global.** The normalizer must sum attention weights across all tiers — a per-tier softmax loses probability mass and breaks calibration.
- **Not a drop-in for sparse-only kernels.** Standard sparse-attention kernels assume a binary "attend or skip" per key; LoD requires per-key precision tags inside the kernel loop.

## Sources

- Paper: *Level of Detail Attention: Allocating Resolution Instead of Sparsity* — Shimose, Cheah, 2026 — [arXiv 2612.06330](https://arxiv.org/abs/2612.06330).
- Related: *Mip-NeRF* — Barron et al., 2021 — origin of the level-of-detail / resolution-allocation framing in neural fields.
- Context: *Native Sparse Attention (NSA)* — DeepSeek, 2025 — the contemporaneous drop-keys baseline LoD argues against.
