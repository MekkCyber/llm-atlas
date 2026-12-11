# RefMem (Refreshable Memory)
*Depth — an RL-trained KV-cache management policy with adaptive, sub-linear memory.*

**TL;DR:** Transformer KV memory grows linearly with context because every produced key-value pair is kept passively. RefMem makes memory **active**: a learned policy re-evaluates each stored KV pair against the latest query and decides whether to keep, drop, or refresh it. The policy is trained first by self-distillation from full-attention, then by RL against task reward. Qwen3-4B-Thinking with RefMem matches full-memory accuracy on six long-context benchmarks at ~3× more training context per step on one H200.

**Prereqs:** [attention](../fundamentals/attention.md), [grpo](../post-training/grpo.md)
**Related:** [mla](../architectures/mla.md), [dca](../fundamentals/dca.md)

---

## What it is

A KV-cache management technique that is **trained end-to-end**, not applied as a post-hoc compressor. The policy decides for each stored KV entry: keep it, drop it, or refresh it (re-encode under the current context). Because entries can be dropped, memory is *sub-linear* in context length under usage patterns where old tokens are irrelevant; because the policy is learned against real task reward, it preserves the entries that actually matter.

## How it works

Two-stage training on top of a pretrained reasoning model:

1. **Self-distillation against full attention.** The policy sees the same context as a full-attention teacher and is trained to produce outputs close to the teacher's while being free to drop/refresh entries. This bootstraps a reasonable prior.
2. **RL against task reward.** Standard online RL (PPO/GRPO-style) with a task reward (e.g. exact-match on long-context QA, reasoning correctness). The policy learns to retain the KV entries that actually influence the reward.

Applied to Qwen3-4B-Thinking at prompt lengths up to 160k tokens. Because memory is bounded, more context fits per training step.

## Why it matters

- **Training-time** long-context has been bottlenecked by linear KV growth; prior KV-compression work (H2O, SnapKV, etc.) is inference-only.
- RefMem trains the policy, so the model and its memory manager co-adapt — the model never sees "full history" as a free resource during RL.
- Serves more concurrent requests at inference: per-request KV footprint is bounded by the learned policy.

## Gotchas & tricks

- The reward signal must care about long-range dependencies, or the policy collapses to "drop everything old" trivially.
- Self-distillation stage is necessary; cold-starting RL on dropping policies hurts early rollouts.
- Not a drop-in replacement for prompt caching — the policy state is model-specific.

## Sources

- Paper: *Training at Long Context via an Adaptive-Size Refreshable Memory* — Nawrot & Ponti, 2026 — [arXiv:2612.10052](https://arxiv.org/abs/2612.10052)
