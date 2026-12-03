# Endogenous Forgetting in RL Post-Training
*Depth — on-policy RL can lose previously-acquired behaviors even with a fixed data distribution; mixing in replayed successful trajectories fixes it.*

**TL;DR:** "Catastrophic forgetting" names the failure mode where new training on a shifted data distribution overwrites earlier behavior. **Endogenous** forgetting is a different thing: it happens during on-policy RL post-training even when the data mix is fixed, because the on-policy distribution naturally drifts away from rare successes the policy *already* had. Replaying previously-successful trajectories alongside new rollouts matches or improves pass@1 and substantially raises pass@k (solution coverage) on reasoning benchmarks.

**Prereqs:** [_rl.md](./_rl.md), [ppo.md](./ppo.md), [grpo.md](./grpo.md)
**Related:** [reasoning/long-cot-rl.md](./reasoning/long-cot-rl.md) · [rejection-sampling.md](./rejection-sampling.md) · [_post-training.md](./_post-training.md)

---

## What it is

A failure mode of on-policy RL with a fixed prompt pool. The policy's rollout distribution drifts step-to-step; previously-rare but correct solution trajectories lose probability mass and eventually drop out of the policy's support. By the end of training, the model can only solve each problem *one* way — the one that happened to compound — even if it had multiple viable paths earlier.

Distinct from catastrophic forgetting (which blames a changing data mix). Endogenous forgetting is produced *by the on-policy update itself*, with the data mix held fixed.

## How it works

The diagnosis is empirical: track pass@k through training. pass@1 can keep improving while pass@k *drops*, which cannot happen under "the policy got strictly better." It means some solution paths the policy used to sample have been pruned out.

The fix is a **trajectory replay buffer**:

1. During RL, cache successful trajectories (at pass time) in a bounded replay buffer.
2. At each training step, mix a fraction of replay rollouts into the on-policy batch alongside fresh rollouts.
3. Advantage is computed on the whole mixed batch; the policy update sees both fresh behaviors and previously-successful ones.

Replay mass is a single hyperparameter; the paper reports small-but-nonzero (10–25%) works across tasks.

## Why it matters

- **Names a scaling barrier.** On-policy RL "plateaus" that look like saturation are often this forgetting phenomenon. Replay converts plateau into continued gains in pass@k.
- **Coverage over collapse.** Keeping multiple solution paths alive matters for downstream rejection-sampling SFT, self-play variants, and ensembling. A policy that collapsed onto one path produces a narrow data distribution for those downstream uses.
- **Cheap fix.** The replay buffer is small and the mixing is a one-line change in the training loop. No new reward model, no new verifier.

## Gotchas & tricks

- **Replay ≠ off-policy training.** The replayed trajectories are old actions from an older policy; the importance ratio in PPO/GRPO starts biased for them. The paper mitigates this by capping the replay fraction and relying on the PPO clip; aggressive off-policy correction is not necessary.
- **Don't replay failures.** Mixing in old failures either does nothing (if advantage is low) or re-teaches bad behavior. Only successful trajectories go into the buffer.
- **Buffer size matters.** A tiny buffer gets overwritten every few steps and is indistinguishable from on-policy. Too large a buffer is dominated by very-old trajectories whose ratios have drifted. A rolling buffer with mild freshness bias is a sensible default.
- **Interacts with KL regularization.** Strong KL to a reference model partly counteracts endogenous forgetting (the reference anchors to earlier behaviors). Replay and KL are complementary, not redundant.
- **Hardest to diagnose when pass@1 looks fine.** The failure is in coverage, not peak. Log pass@k alongside pass@1 or you'll miss it.

## Sources

- Paper: *Endogenous Forgetting in RL Post-Training* — Shen, Milani, Krishnamurthy, Ash, Microsoft Research, 2026, arXiv 2611.35529.
- Related: [grpo.md](./grpo.md), [ppo.md](./ppo.md) (the algorithms this concerns), [rejection-sampling.md](./rejection-sampling.md) (downstream use of coverage).
