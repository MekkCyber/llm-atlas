# Hierarchical Decoding Policy
*Depth — an RL-trained two-level policy that picks a decoding hyperparameter (block size, sampling temperature, rollout length) per input, with a low-level generator that conditions on that choice.*

**TL;DR:** A **hierarchical decoding policy** learns to pick decoding-time control variables per input rather than holding them fixed. HiBlock (U. Queensland, 2027) instantiates this for diffusion LLMs, where the control variable is **block size**: a high-level controller chooses one per input, and a low-level generator decodes under that choice. Both levels are trained jointly with GRPO on a shared reward. The result improves cross-domain generalization on diffusion LLMs, which otherwise need hand-tuned block sizes per domain.

**Prereqs:** [post-training/grpo.md](../post-training/grpo.md)
**Related:** [post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md)

---

## What it is

Treat a decoding hyperparameter as an action in an RL problem. The high-level policy `π_H(b | x)` picks a control `b` (block size, decoding schedule, draft length) conditioned on the input `x`; the low-level policy `π_L(y | x, b)` emits the answer under that control. Reward is computed on the final answer and backpropagated to both levels.

## How it works

HiBlock's concrete instantiation for diffusion LLMs:

- `π_H`: a small head that outputs a distribution over block sizes (e.g. {4, 8, 16, 32, 64}) given the input.
- `π_L`: the diffusion LLM itself, now conditioned on the selected block size.
- **Shared GRPO**: sample block sizes from `π_H`, roll out under each, score the answers, compute group-relative advantages, and propagate them to both levels.
- Over training, `π_H` learns to match block size to prompt shape (math prefers smaller blocks; open prose prefers larger), and `π_L` learns to *exploit* each size it gets.

The pattern generalizes cleanly to other decode-time controls: speculative-decode draft length, sampling temperature schedule, thinking-budget tokens for reasoning models.

## Why it matters

Fixed decoding hyperparameters leave large, free gains on the table for LLMs used across domains. A two-level RL formulation turns them into learned behavior. Especially impactful for diffusion LLMs, which are currently brittle across domains; also a candidate for autoregressive models where speculative-decode block size has to be hand-tuned per workload.

## Gotchas & tricks

- Reward must depend on the answer, not the control choice directly, or `π_H` collapses to the single most-rewarded block size regardless of input.
- GRPO's group-relative baseline is a fit here: per-input, per-block groups give stable signal to both levels.
- Adds a small decode-time overhead (one `π_H` call per input). Negligible versus total generation cost.
- Watch overfit of `π_H` to the training distribution of prompt shapes — the benefit is cross-domain, so held-out domain eval is essential.

## Sources

- HiBlock: Learning Hierarchical Block-Size Policy for Cross-Domain Generalisation in Diffusion Large Language Models — Tang, Qiu, Huang (U. Queensland), 2027 — [arXiv:2612.47860](https://arxiv.org/abs/2612.47860)
