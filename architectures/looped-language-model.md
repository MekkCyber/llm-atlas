# Looped Language Model (Dory-style)

*Depth — a shared recurrent block applied 1…K times per token, trained with depth distillation.*

**TL;DR:** A looped LM has a single recurrent block (Gated DeltaProduct layers + attention, in Dory2.0) that is applied 1 to $K$ times per token. One checkpoint therefore serves several compute budgets — "cheap draft" at low loop count, "careful" at high loop count. The glue that makes it work at quality is **depth distillation**: the model-at-more-loops is its own teacher for the model-at-fewer-loops. Last-loop KV caching and self-speculative decoding make serving practical. Dory2.0 4B goes from 43.3 → 58.6 average across 13 benchmarks from 1 → 4 loops, with 44% shorter outputs.

**Prereqs:** [transformer-block.md](./transformer-block.md)
**Related:** [_moe.md](./_moe.md) · [../pre-training/mtp.md](../pre-training/mtp.md) · [../inference/README.md](../inference/README.md) · [../post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md)

---

## What it is

A looped language model is a weight-tied Transformer where a shared block is re-applied a chosen number of times per token position. Prior looped LMs had two persistent problems:
1. Parameter reuse alone, at matched per-token compute, does **not** beat untied baselines (see the negative result at [arXiv:2612.45939](https://arxiv.org/abs/2612.45939)).
2. Choosing the loop count at inference is brittle without explicit supervision for each depth.

Dory2.0 addresses both by training the model *jointly* at multiple loop counts and adding self-distillation along the depth axis.

## How it works

Let the shared block be $g_\theta$ and let $h^{(\ell)}_i$ be the hidden state at position $i$ after $\ell$ loops. For every token:

$$
h^{(\ell+1)}_i = g_\theta(h^{(\ell)}_i, \text{cache}), \quad \ell = 0, \ldots, L-1, \; L \in \{1, 2, 3, 4\}
$$

Training objective = next-token prediction at each loop count, **plus** a depth-distillation term that matches the $\ell$-loop logits (student) to the $\ell{+}1$-loop logits (teacher) from the same forward pass. Serving tricks:

- **Last-loop KV caching.** Only the final loop's keys/values go into the cache; earlier loops reuse them when running at lower $L$.
- **Self-speculative decoding.** Use low-$L$ as the draft and high-$L$ as the target; both come from the same checkpoint.

## Why it matters

- **One model, many budgets.** No separate draft/target pair, no model switching — the same weights dial compute at serving time.
- **Monotone quality.** Depth distillation makes accuracy rise with loop count on 13/13 benchmarks reported, not just on average.
- **Clean mental model.** Separates the two things the looping literature conflated: parameter reuse (does not help alone) vs. explicit depth supervision (does).
- Released in BF16, NVFP4, and GGUF — deployable end-to-end.

## Gotchas & tricks

- Without depth distillation the loop-count curve is flat or U-shaped — the self-distillation term is load-bearing.
- Last-loop KV caching assumes the representation stabilises at the last loop; it does for Dory2.0 but is not guaranteed for arbitrary architectures.
- Self-speculative decoding inherits the usual mismatch-rejection failure mode: on tokens where low- and high-loop disagree a lot, acceptance collapses and wall-clock wins vanish.
- Matched-compute comparison is important when reporting gains — the paper reports at fixed compute per loop, not at fixed model size.

## Sources

- Paper: *Dory2.0 4B: A Looped Language Model That Teaches Itself* — Ladhak, Acharya, Renduchintala et al., NVIDIA, 2026 — [arXiv:2612.47240](https://arxiv.org/abs/2612.47240)
- Related (negative result): *Does Looping Really Reduce Chain-of-Thought Length in Reasoning LLMs?* — Chen et al., 2026 — [arXiv:2612.45939](https://arxiv.org/abs/2612.45939)
