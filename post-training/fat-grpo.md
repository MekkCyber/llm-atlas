# FAT-GRPO (Pareto-Ranked Advantage GRPO)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A GRPO variant for tasks with multiple intrinsic objectives. Instead of scalarizing a reward into one number (quality + λ · latency, say), FAT-GRPO ranks rollouts by **Pareto dominance** over the objective vector and uses that rank to compute advantages. The policy learns to push the whole Pareto frontier rather than a single scalarized point. Introduced in Confucius4-T3PO for simultaneous machine translation (quality vs. latency).

**Prereqs:** [grpo.md](grpo.md), [_rl.md](_rl.md)
**Related:** [rlvr.md](rlvr.md), [_rewards.md](_rewards.md), [rl-prompt-curation.md](rl-prompt-curation.md)

---

## What it is

Many LLM post-training tasks have genuinely multi-objective rewards: translation (quality, latency), reasoning (accuracy, response length), safety (helpfulness, refusal rate), agents (success, cost). The usual recipe scalarizes these with hand-tuned weights, but the resulting policy sits at one point on the Pareto surface — and pushing to a new point means retraining.

FAT-GRPO replaces the scalar reward with a *Pareto rank* over the group of G rollouts. The advantage still group-normalizes (that's the "GRPO" part); only the raw score is swapped from "weighted sum" to "non-dominated rank."

---

## How it works

For each prompt q, sample G responses. Compute the multi-objective reward vector for each — e.g., for simultaneous translation, $(COMET_i, -\text{latency}_i)$ where higher is better in both.

1. **Compute Pareto rank.** Rollout $o_i$ Pareto-dominates $o_j$ if it is at least as good on every objective and strictly better on at least one. Assign rank 1 to the non-dominated set, rank 2 to the non-dominated set after removing rank-1, and so on (standard NSGA-II layering).
2. **Convert rank to reward.** Map rank to a scalar: common choice is $r_i = -\text{rank}(i)$ or a normalized position like $(G - \text{rank}_i) / G$.
3. **Standard GRPO advantage.** Group-mean and standard-deviation normalize these rank-derived rewards, then feed into the standard PPO-clipped surrogate with KL to the reference.

The policy gradient then pushes the distribution toward *dominating* behaviors regardless of which objective dimension improves — the whole frontier is pulled forward.

---

## Why it matters

- **No reward-weight dark art.** You don't have to guess the β that balances two objectives; the Pareto rank handles it structurally.
- **Full-frontier training.** One trained policy can be decoded at different operating points (e.g., high-quality vs. low-latency translation) because it learned the trade-off, not a point.
- **General recipe.** Works anywhere GRPO works and more than one thing matters: reasoning length vs. accuracy, safety vs. helpfulness, cost vs. quality.

In Confucius4-T3PO on ACL 60/60 En–Zh, the model hits 86.95 COMET at mean segment length 4.50 words and 85.65 COMET at 2.82 words from a *single* policy decoded differently.

## Gotchas & tricks

- **Group size matters.** With small G (e.g., 4), the Pareto rank becomes very coarse — most rollouts tie. Use G ≥ 16 to get a useful rank distribution.
- **Noisy objectives** flip dominance decisions. Smooth each objective (average over multiple decodings or evaluators) before ranking.
- **Degenerate frontiers.** If one objective dominates in variance, the rank effectively reduces to a one-dim sort. Standardize each objective before computing dominance.
- **Operating-point selection** at inference requires the decode-time knob (beam width, latency-wait threshold, etc.) to be usable; otherwise frontier-wide training doesn't translate to deployable range.

## Sources

- Paper: *Confucius4-T3PO: simulTaneous Translation via pareTo Policy Optimization* — Wu, Liu, Cheng, Duan, 2026 — [arXiv:2612.36232](https://arxiv.org/abs/2612.36232).
