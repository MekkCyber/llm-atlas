# Stochastic Rounding
*Depth — probabilistic rounding that preserves expectation under low-precision quantization, enabling end-to-end low-precision RL.*

**TL;DR:** Round-to-nearest (RTN) quantization discards small updates that fall below the quantization grid — fatal for RL, where per-step gradients are tiny. Stochastic rounding (SR) rounds to the nearest grid point with probability proportional to distance, so expected update equals the true update. Enables RL *directly on the released 4-bit / 8-bit model* with no high-precision master weights: a 26B MoE trained in release format with SR matches 16-bit training on held-out tasks at **2.75× less weight memory and ~2× faster decoding**.

**Prereqs:** [_number-formats.md](_number-formats.md), [fp8.md](fp8.md), [../pre-training/fp8-training.md](../pre-training/fp8-training.md)
**Related:** [../post-training/_rl.md](../post-training/_rl.md), [../post-training/grpo.md](../post-training/grpo.md)

---

## What it is

A rounding primitive: given a real value `x` to round to the grid `{g_lo, g_hi}` with `g_lo < x < g_hi`, RTN picks the nearer of the two, while stochastic rounding picks `g_hi` with probability `(x - g_lo) / (g_hi - g_lo)` and `g_lo` otherwise. Expected outcome is exactly `x`. The *bias* of SR is zero; its *variance* is nonzero but bounded, and averages out across many updates.

In training, this matters wherever accumulated small quantities would be lost under deterministic rounding. The paradigmatic case:

- Current weight `w` (quantized, 4-bit or 8-bit).
- Gradient update `η · ∇` with magnitude much smaller than one quantization step.
- RTN: `round(w + η · ∇) = w` (update lost).
- SR: `round(w + η · ∇) = w + 1 step` with probability proportional to `η · ∇`, else `w`. On average, many steps accumulate correctly.

## How it works

The Stochastic-Rounding-for-RL paper applies SR at the critical conversion points in a low-precision training pipeline:

- **Master-weight → stored-weight updates.** When the master weight is already in release format (4-bit or 8-bit FP), small RL gradients normally vanish; SR injects them probabilistically.
- **Matmul accumulation outputs.** SR on the rounding back to the stored format preserves gradient information at the end of each step.
- **Optimizer-state quantization.** If optimizer moments are also quantized, SR on their updates keeps them from freezing.

On a 26B parameter MoE, **release-format training matches 16-bit training** on held-out tasks with **2.75× less weight memory** and about **2× faster decoding**. This is end-to-end: the model shipped in low precision can be post-trained in low precision, with no high-precision master kept around.

## Why it matters

The standard low-precision training story is "store master weights in high precision, round for compute". For post-release RL that's wasteful — the 4-bit weights have already shipped; keeping a 16-bit master is purely bookkeeping overhead. Stochastic rounding collapses the two: the 4-bit (or 8-bit) weights *are* the master, and SR keeps gradient information flowing. Three practical consequences:

- **On-device RL.** Edge devices can run RL post-deploy with only the serving-precision weights resident.
- **Online RL during serving.** Production clusters can run RL updates without doubling the HBM footprint.
- **Rapid distillation.** Distillation cycles no longer need a high-precision intermediate.

## Gotchas & tricks

- **Not free variance.** SR injects per-step noise; aggressive low precision (FP4) combined with large learning rates can blow up. Tune LR lower, momentum higher.
- **Deterministic reproducibility.** SR means two runs with the same seed and data may produce different trained weights unless the RNG stream is also replayed. Checkpoint with RNG state.
- **Asynchronous RL amplifies stale-gradient issues.** The paper reports success on *async* RL, but the interaction of SR noise with staleness needs care; verifier-based rewards (not value-model) tend to be more robust.
- **Not just for RL.** SR has a long pedigree in low-precision pretraining (Gupta et al. 2015) and is used heavily in neuromorphic and FP8 training; the novelty here is making it the enabling mechanism for *release-format* end-to-end training.

## Sources

- Paper: *Stochastic Rounding Enables End-to-End Low-Precision Asynchronous RL* — 2026 — [arXiv:2612.18291](https://arxiv.org/abs/2612.18291)
- Prior: Gupta et al., *Deep Learning with Limited Numerical Precision*, ICML 2015 — foundational stochastic-rounding-for-DL result.
