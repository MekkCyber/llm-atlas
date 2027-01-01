# CIPS — Correct-Incorrect Prefix Score

*Depth — a model-free dense credit signal for RLVR, built from rollouts you already have.*

**TL;DR:** For each prefix produced inside a grouped RLVR rollout, CIPS contrasts the log-likelihood the policy assigns to the group's *correct* completions against the log-likelihood it assigns to the group's *incorrect* completions. That contrast is used as a dense per-prefix credit signal in place of (or in addition to) the outcome reward. No learned reward model, no extra rollouts, no LLM judge — the only inputs are the rollouts that GRPO already collected. Reaches Dr.GRPO's final performance with ~25% less training time.

**Prereqs:** [rlvr.md](./rlvr.md), [grpo.md](./grpo.md)
**Related:** [_rewards.md](./_rewards.md) · [reasoning/prm.md](./reasoning/prm.md) · [reasoning/orm.md](./reasoning/orm.md) · [_rl.md](./_rl.md)

---

## What it is

RLVR with GRPO normally gets one scalar reward per rollout (did the final answer verify?). That's sparse: the policy learns only from terminal verification and has to back-propagate credit through the whole chain itself. Prior dense-credit methods either (a) train a separate **Process Reward Model** (PRM) or (b) use the log-likelihood of the correct answer at each prefix as a dense signal. Option (a) is expensive and brittle; option (b) leaks spurious context — the likelihood of the correct answer under a given prefix is high not only when the prefix is *on-track* but also when the prefix contains tokens that happen to raise any continuation's probability.

CIPS is the contrastive fix: score a prefix by how much it raises correct-answer likelihood **above** incorrect-answer likelihood, using incorrect answers drawn from the same rollout group. Everything stays within the verifier + GRPO stack.

## How it works

For a prompt $x$, sample a group of rollouts $\{y_i\}_{i=1}^G$ and verify each. Split into $Y^+$ (correct) and $Y^-$ (incorrect). For a prefix $p$ of one rollout:

$$
\text{CIPS}(p) = \log \pi_\theta(Y^+ \mid x, p) - \log \pi_\theta(Y^- \mid x, p)
$$

where $\log \pi_\theta(Y^\pm \mid x, p)$ is the average log-likelihood the policy assigns to continuations in each set. Use CIPS in place of (or combined with) the outcome return inside the GRPO update. No new samples, no new model.

## Why it matters

- **Cheap.** Zero extra rollouts. The wrong-answer likelihoods are computed on sequences already sampled.
- **Robust.** Subtracting a same-prompt baseline cancels the spurious-context leak that plain prefix-likelihood credit suffers from.
- **Drop-in.** Slots into any GRPO-flavoured RLVR pipeline; no new hyperparameters to tune beyond a weight on the dense term.
- Reported: outperforms outcome-only and prior dense-credit methods across several models and tasks, and reaches Dr.GRPO's final performance with ~25% shorter training time.

## Gotchas & tricks

- CIPS degrades when the group has zero or one class (all correct / all incorrect). The paper falls back to outcome-only credit on those groups.
- CIPS is a per-prefix *contrastive* score, not a well-calibrated probability; weights it against the outcome return rather than replacing it outright in most settings.
- The comparison is intra-group, so larger $G$ gives smoother signal but raises rollout cost — the sweet spot is similar to GRPO's default $G$.

## Sources

- Paper: *CIPS: Correct-Incorrect Prefix Score as a Baseline for RL with Verifiable Rewards* — Weers, Rueckert, Menten, 2026 — [arXiv:2612.36549](https://arxiv.org/abs/2612.36549)
