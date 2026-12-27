# NPO — Nesterov Policy Optimization
*Depth — off-policy RLVR for LLMs via policy mirror descent plus Nesterov-accelerated anchor update, with no importance ratios.*

**TL;DR:** Off-policy RL on LLMs (asynchronous rollouts, stale policies, FP4 quantized actors) usually relies on importance sampling to correct for drift — and the ratios blow up, requiring clipping that either stalls or destabilizes training. NPO removes importance ratios entirely: regularize updates toward a slow-moving **anchor policy** via policy mirror descent, and accelerate the anchor with **Nesterov lookahead**. Reported to avoid collapse where GRPO drifts, while keeping general-text perplexity near the base model.

**Prereqs:** [ppo](ppo.md), [grpo](grpo.md), [online-policy-mirror-descent](reasoning/online-policy-mirror-descent.md)
**Related:** [rlvr](rlvr.md), [_rl](_rl.md)

---

## What it is

An off-policy policy-gradient algorithm for RLVR on LLMs. Where PPO/GRPO use a clipped importance ratio `π_θ(a|s) / π_old(a|s)` to reweight stale samples, NPO treats the stale policy as a **reference** in a mirror-descent step and never computes the ratio.

## How it works

NPO's objective at step `t`:

```
θ_{t+1} = argmax_θ  E[R · log π_θ(a|s)]  -  β · KL(π_θ || π_anchor)
```

with two twists:

1. **Slow anchor**: `π_anchor` is a parameter-averaged copy of recent `π_θ`, updated as `θ_anchor ← (1 − α) · θ_anchor + α · θ`.
2. **Nesterov lookahead**: before the KL penalty is evaluated, the anchor is moved along its recent velocity: `θ_anchor^look = θ_anchor + γ · (θ_anchor − θ_anchor^prev)`. Penalize against `θ_anchor^look` instead of `θ_anchor`.

The mirror-descent framing means the update is **well-posed without importance ratios** — the KL term handles off-policyness implicitly, and the slow + accelerated anchor controls staleness.

## Why it matters

- **Operational**: asynchronous rollouts, FP4 quantized actors, and multi-worker generation are standard at frontier scale. Algorithms that don't require importance-ratio bookkeeping are simpler and more robust.
- **Capability preservation**: NPO is reported to keep perplexity on general pre-training text close to the base model, where GRPO-style methods drift. The KL-to-anchor term acts as a built-in capability anchor.
- **Theoretical grounding**: another worked example of policy mirror descent as the right lens for LLM RL (see also Online PMD / Kimi k1.5).

## Gotchas & tricks

- Three hyperparameters to tune: `β` (KL weight), `α` (anchor smoothing), `γ` (Nesterov momentum). The paper's defaults on Qwen3.6-35B-A3B are reasonable starting points.
- The anchor is a full model copy — doubles memory during training. Can be sharded/offloaded.
- Nesterov lookahead can over-shoot if `γ` is too large; the authors recommend adaptive scaling by observed drift.
- Works with FP4-quantized asynchronous rollouts out of the box because there's no importance ratio to amplify quantization noise.

## Sources

- Paper: *Nesterov Policy Optimization* — Jiang, Jia, Wu, Cheng, Lv, Peng, Huang, Dong, Cui, Wei, 2026 — Microsoft Research — https://arxiv.org/abs/2612.41057
- Related: *Policy Mirror Descent for RLHF* / Kimi k1.5 notes — https://arxiv.org/abs/2501.12599
