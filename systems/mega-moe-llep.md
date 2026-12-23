# Mega MoE + LLEP
*Depth — persistent-kernel MoE dispatch/compute/combine with least-loaded expert parallelism.*

**TL;DR:** A fused persistent-kernel implementation of MoE forward/backward that keeps dispatch, expert GEMMs, and combine inside one kernel launch in MXFP8, and rebalances work across ranks *inside* the kernel via least-loaded expert parallelism (LLEP). Up to 5.3× faster than Mega MoE under extreme imbalance, 1.22× average speedup on DeepSeek-V4-Flash traffic on Blackwell.

**Prereqs:** [_moe](../architectures/_moe.md), [capacity-factor](../architectures/capacity-factor.md), [aux-loss-free-balancing](../architectures/aux-loss-free-balancing.md)
**Related:** [dualpipe](dualpipe.md), [fp8-training](../pre-training/fp8-training.md), [intellect-4 case study](../case-studies/intellect-4.md)

---

## What it is

Two related contributions in one artifact:

1. **Mega MoE kernel** — a persistent CUDA/HIP kernel that fuses the three stages of MoE forward (dispatch → expert GEMMs → combine) and their backward counterparts, in MXFP8, without returning to global memory between stages.
2. **LLEP (least-loaded expert parallelism)** — a dynamic re-sharding of expert work across ranks *inside the kernel*, based on observed token load per expert in the current micro-batch.

## How it works

### Persistent kernel

Standard MoE training has multiple kernel launches: a dispatch kernel, per-expert GEMM kernels, a combine kernel. Each launch costs sync + global memory traffic. Mega MoE keeps resident threadblocks alive across the three stages, passing tiles through shared memory / L2 rather than HBM, with MXFP8 for both forward and backward (stochastic rounding on weights).

### LLEP

Under aux-loss-free balancing (or any imbalance-permitting scheme), expert loads can skew by more than the per-rank capacity. Static expert parallelism places expert `e` on rank `r(e)`; a hot expert bottlenecks that rank. LLEP re-shards work *within the kernel*:

1. Per micro-batch, measure tokens-per-expert.
2. Rank the experts by load; assign hot experts proportionally to ranks (not 1:1).
3. Slice hot experts across multiple ranks; stitch outputs during the combine stage.

The scheduler lives inside the kernel's launch bounds, so no host-side dispatch is involved.

## Why it matters

- **Imbalance survival.** Modern balancing schemes (aux-loss-free, bias-based, expert choice) allow transient load spikes for training-quality reasons. LLEP lets the kernel absorb those spikes rather than paying sync cost.
- **Benchmark.** Up to **5.3×** faster under extreme imbalance; **1.22×** average on real DeepSeek-V4-Flash routing traffic. Measured on Blackwell (B200) hardware.
- **MXFP8 throughout** — matches the numerical regime of modern quantization-aware training without casting back to higher precision between stages.

## Gotchas & tricks

- **Blackwell-specific scheduling.** Reported numbers are on B200. H100 can run a stripped-down version but loses some of the gain.
- **Kernel-local balancing ≠ global balancing.** LLEP smooths rank-level load; it does not fix long-tail expert hoarding, which still needs aux-loss-free or similar at the routing-policy level.
- **Backward pass is the harder part.** Fusing backward with dynamic re-sharding needs careful bookkeeping of which rank got which tile.
- **Combine-stage stitching cost.** Over-sharding a hot expert multiplies combine traffic; LLEP must trade sharding factor vs combine overhead per micro-batch.

## Sources

- Paper: *INTELLECT-4* — Prime Intellect Team — 2026 — [arXiv:2612.35428](https://arxiv.org/abs/2612.35428)
