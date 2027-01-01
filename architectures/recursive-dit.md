# Recursive Diffusion Transformers (R-DiT)

*Depth — adding recursion depth as a third compute-scaling axis for diffusion transformers.*

**TL;DR:** Classical DiT scaling runs along two axes: more sampling steps or more parameters in the denoiser. R-DiT adds a third — **recursion depth**. Inside each denoising step, the same Transformer block is re-applied $k$ times, with a modulation that conditions on *both* diffusion time $t$ and recursion step $j$. A time-adaptive schedule spends more loops on noisier steps under a fixed total compute budget. Result: FID 2.25 on ImageNet-256 with a **single** block (1.65 with three) and GenEval 13.46 → 81.12 on text-to-image with one multimodal block.

**Prereqs:** [transformer-block.md](./transformer-block.md), [multi-head-attention.md](./multi-head-attention.md)
**Related:** [_moe.md](./_moe.md) · [../fundamentals/rope.md](../fundamentals/rope.md)

---

## What it is

A DiT normally stacks $L$ Transformer blocks, each with its own parameters, applied once per denoising step. R-DiT reuses a small number of blocks many times within each step. That trades parameters for recursive compute: the model gets *effective* depth without the parameter and memory cost.

Two ingredients turn "just loop the block" into something that actually trains:

1. **Recursion modulation.** Conditioning the block on $(t, j)$ — diffusion time **and** recursion index — so each pass plays a distinct role along the denoising trajectory. Plain weight-tied recursion without this conditioning is known to underperform (cf. the looped-LLM audit at [long-cot-rl](../post-training/reasoning/long-cot-rl.md) territory).
2. **Time-adaptive recursion.** Allocate the fixed recursion budget unequally across diffusion steps: noisier steps (large $t$) get more loops, near-clean steps fewer.

## How it works

Let the shared block be $f_\theta$. For denoising step $t$ with hidden state $h_0$ and recursion budget $k_t$:

$$
h_{j+1} = f_\theta(h_j \mid \phi(t, j)), \quad j = 0, \ldots, k_t - 1
$$

where $\phi(t, j)$ is the recursion modulation (e.g. sinusoidal embeddings of both $t$ and $j$, injected into AdaLN scales/shifts). The denoised estimate at step $t$ is $h_{k_t}$. The budget $\{k_t\}$ is learned or scheduled so that $\sum_t k_t$ matches the target FLOPs.

## Why it matters

- **Parameter-efficient scaling.** Quality gains from more compute without proportional parameter growth — useful for on-device, edge, and memory-bound training.
- **Crosses modalities.** Reported gains on image, language, *and* molecular diffusion. The recursion axis is not modality-specific.
- **Composable.** Recursion stacks on top of any DiT backbone; no change to the solver or schedule.

## Gotchas & tricks

- Without recursion modulation, loops collapse to a fixed point and quality degrades — the modulation is the difference between "deep" and "stuck".
- Memory during training scales with the *unrolled* graph: you must either gradient-checkpoint each loop or use a truncated-BPTT variant.
- Time-adaptive recursion is where most of the compute win comes from. Uniform-$k_t$ R-DiT matches parameter-efficiency but not the FID gains.
- Caveat to entry #8 of the 2026-12-31 digest: recursion modulation plus time-adaptive budgeting is what makes recursive depth scale here — plain parameter-tied looping alone does not (that's the negative result for LLMs).

## Sources

- Paper: *R-DiT: Recursive Diffusion Transformers* — Jung, Park, Yu et al., KAIST, 2026 — [arXiv:2612.48479](https://arxiv.org/abs/2612.48479)
