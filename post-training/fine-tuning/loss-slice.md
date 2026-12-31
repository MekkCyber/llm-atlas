# LossSlice
*Depth — dependency-aware sparse-loss training for multi-turn agent corpora on Shared-KV Transformers.*

**TL;DR:** Multi-turn agent training sequences are long but mostly unsupervised: only 9–15% of token positions actually contribute to the loss (the rest is tool output, environment echo, prior-turn context). Standard dense forward/backward wastes most of its compute. LossSlice traces each supervised position's dependency back through a Shared-KV Transformer's attention, then slices the forward/backward across GPUs so compute lands where loss is. Reports speedups on Gemma-4-E4B SFT, online GRPO, and LoRA updates.

**Prereqs:** [../../architectures/mla.md](../../architectures/mla.md), [../grpo.md](../grpo.md)
**Related:** [../../systems/dualpipe.md](../../systems/dualpipe.md) · [../../systems/partial-rollouts.md](../../systems/partial-rollouts.md) · [README.md](README.md)

---

## What it is

A training-time systems technique for multi-turn agent corpora on Shared-KV architectures (MLA-style, where a single KV stream feeds many downstream positions). LossSlice precomputes, per sequence, the subset of (position, layer) cells that any supervised token depends on, and rearranges the device schedule so that each GPU does only that work. Positions that aren't on the dependency chain of any loss-bearing token are handled by a cheaper "context-access" pass that produces KV but never writes to the loss.

## How it works

1. **Measure the loss mask.** For each training sequence, mark positions that contribute to the loss — assistant tokens, SFT-target spans, or RL-advantage spans. The paper reports this is 9–15% of positions for multi-turn agent corpora.
2. **Dependency trace.** For a Shared-KV layer stack, a supervised position at step $t$, layer $\ell$ depends on earlier KV cells $(s, \ell' \leq \ell)$ along the attention path. Trace this backwards to produce a boolean dependency mask over the full (position × layer) grid.
3. **Slice for devices.** Rebuild the sharding so each GPU owns a contiguous piece of the dependency mask. Context positions (no downstream loss) are handled in a lightweight pass that only needs to emit KV for later layers.
4. **Backward only on the mask.** Gradients flow only through dependency-marked cells. Context cells have no gradient path.
5. **Online-RL and LoRA extensions.** For GRPO, re-use the same mask across rollouts in a group. For LoRA, the authors report that replaying a small "local window" of the Shared-KV around each supervised token is enough to recover most prediction fidelity while cutting update cost.

The savings compound with sequence length because the fraction of supervised positions stays roughly constant while the dense-training cost is quadratic (attention) or linear-with-a-large-constant (MLP).

## Why it matters

- **Multi-turn is the new post-training workload.** Agent SFT and agent RL sequences are long and mostly environment echo. Dense compute on those tokens is a straight waste; LossSlice gives a principled way to drop it at the systems level, not the algorithm level.
- **Natural fit for Shared-KV / MLA.** The Shared-KV structure makes the dependency trace tractable — there's one KV stream, so the mask is a clean grid rather than a per-head tangle.
- **Works for SFT, online RL, and LoRA.** The mechanism is the same; only the mask definition changes (SFT labels vs RL-advantage span vs LoRA-target span).
- **Complements, doesn't replace, parallelism.** Pipeline / tensor / expert parallelism are orthogonal: LossSlice sits inside the per-device schedule.

## Gotchas & tricks

- **Dependency mask must be exact.** If a supervised token depends on a context position through a cross-attention path you didn't trace, you'll silently lose gradient. Validate by running a small dense-vs-sliced comparison on a few sequences before trusting the speedup.
- **Not useful on dense-loss corpora.** Classic language-modeling pretraining supervises every token; the mask covers everything and LossSlice collapses to the dense baseline. The win is specifically on sparse-loss workloads.
- **GRPO window reuse requires fixed trajectories.** For on-policy RL where each rollout is a fresh sequence, you recompute masks per rollout. The amortization helps most when groups share a long shared prefix.
- **LoRA "local window" is approximate.** The replay-a-local-window fidelity trick is a quality tradeoff — fine for LoRA updates, less safe for full fine-tuning.
- **Pairs well with [../../systems/dualpipe.md](../../systems/dualpipe.md).** DualPipe hides comms by overlapping; LossSlice removes compute. Stack them.

## Sources

- Paper: *LossSlice: Decoupling Context Access from Token Updates in Shared-KV Transformers* — Hong et al., 2026 — arXiv [2612.46746](https://arxiv.org/abs/2612.46746).
- Related: [../../architectures/mla.md](../../architectures/mla.md) — the Shared-KV architecture LossSlice specializes to.
