# Quantization Scientist (QScientist)

*Depth — an agentic framework that discovers model-, GPU-, and workload-specific quantization recipes by searching the joint (scheme, kernel) space.*

**TL;DR:** QScientist is a fully automated agent that proposes quantization schemes, writes matching GPU kernels, benchmarks them on the target hardware, and iterates. Unlike template-matching auto-quantizers that pick among fixed schemes (W4A8, MXFP4, NVFP4), QScientist co-searches **scheme + kernel + per-layer pattern** in one loop. In a 4-hour search budget it reached 1.26× over MACaQ on an RTX PRO 6000 and 1.23× over NVIDIA NVFP4 on an H200 via vLLM, at matched downstream accuracy.

**Prereqs:** [_number-formats.md](_number-formats.md), [fp8.md](fp8.md)
**Related:** [../agents/README.md](../agents/README.md)

---

## What it is

Quantization recipes have historically been hand-crafted: a human picks the scheme (e.g., W4A8 with GPTQ), the group size, the calibration data, and writes the kernel. The space of combinations is enormous — even picking among standard formats on a per-layer basis blows up combinatorially — and the right choice depends on the target GPU's memory hierarchy, tensor-core support, and the workload's token-length distribution.

QScientist treats this as a **search problem for an LLM agent**. The agent proposes a quantization configuration, writes the kernel that supports it, measures throughput and accuracy on the target hardware, and refines. The search runs for a fixed wall-clock budget (the paper uses 4 hours).

## How it works

The agent loop at each iteration:

1. **Propose.** Given current state, the agent emits a quantization spec: per-layer format (MXFP4 / NVFP4 / weight-only INT4 / FP8 activations), group sizes, calibration choice, and a kernel skeleton.
2. **Compile.** Instantiate the kernel for the target GPU (CUTLASS/Triton template filled in by the agent).
3. **Measure.** Run benchmark forward passes on the target workload, measure throughput (tokens/s), latency, and downstream accuracy on a held-out set.
4. **Judge.** Score against the Pareto frontier of previous iterations. Accept, reject, or flag for mutation.
5. **Iterate.** Agent proposes mutations around the best-so-far.

Two design choices that make the loop work:

- **Co-design with kernels.** A quantization scheme without a matching kernel is useless on hardware; QScientist always proposes both together. Most auto-quantization tools only tune the scheme.
- **Per-layer heterogeneity.** The agent is free to pick different schemes per layer, including novel combinations (e.g., MXFP4 weights + FP8 activations + per-channel scales on attention output).

## Why it matters

- **Shifts quantization from fixed recipe to deployment-specific search.** A good default scheme is quietly far from the best scheme for *this* model on *this* GPU with *this* workload — QScientist closes the gap automatically.
- **Explicit co-design.** Kernels and schemes are typically developed by separate teams on separate schedules; coupling them in the search loop finds combinations neither would propose alone.
- **Pareto-beats hand-tuned baselines.** Reported 1.26× over MACaQ on RTX PRO 6000; 1.23× over NVIDIA NVFP4 on H200 via vLLM. At matched accuracy.
- **General template.** The agent-driven search pattern applies beyond quantization — kernel autotuning, scheduling, parallelism partitioning.

## Gotchas & tricks

- **Agent needs good kernel priors.** Starting from scratch is too slow; the paper seeds the agent with a library of validated kernel skeletons. Garbage-in-garbage-out applies.
- **Accuracy evaluation is the bottleneck.** The downstream eval dominates wall-clock; use cheap proxies (small held-out sets) with occasional full evaluation.
- **GPU-specific; recipes don't transfer.** A QScientist-discovered scheme for H200 won't be optimal on RTX PRO 6000. Re-run per target.
- **Accuracy regressions can slip past.** The scoring function must include a hard accuracy floor, or the agent will chase throughput past the acceptable loss. The paper uses matched-accuracy framing.
- **4 hours is the benchmarked budget.** Smaller budgets give smaller gains; larger budgets plateau — the search shape matters more than the ceiling.

## Sources

- Paper: *Quantization Scientist: Agent-Driven Discovery of Optimized Quantization Recipes for LLM Serving* — Wong, Luk, Zhao (Imperial College London / Quettaflop AI) — 2026 — [arXiv:2612.12957](https://arxiv.org/abs/2612.12957).
