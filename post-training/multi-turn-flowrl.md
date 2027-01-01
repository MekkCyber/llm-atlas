# Multi-Turn FlowRL / FlowBalance

*Depth — outcome-grounded RL for multi-turn agents where a trajectory mixes policy actions with environment observations.*

**TL;DR:** Naive application of GRPO to multi-turn agent trajectories miscredits environment tokens — they are observations, not actions — and smears terminal reward across long histories. Multi-Turn FlowRL fixes this by scoring **only policy-action tokens** against a frozen reference, constructing targets from whole episodes, and carrying those targets into training segments via fixed per-group offsets and per-action-token weights. Multi-Turn FlowBalance adds an extra guidance signal held fixed during each update. On ALFWorld and AppWorld, FlowRL beats GRPO by up to +4.69 / +5.91 points respectively at matched training budget.

**Prereqs:** [grpo.md](./grpo.md), [_rl.md](./_rl.md)
**Related:** [rlvr.md](./rlvr.md) · [_rewards.md](./_rewards.md) · [reasoning/long-cot-rl.md](./reasoning/long-cot-rl.md) · [../agents/README.md](../agents/README.md)

---

## What it is

A multi-turn agent trajectory is $\tau = (s_0, a_0, o_1, a_1, o_2, \ldots)$ — action tokens $a_t$ are emitted by the policy, observation tokens $o_t$ come from the environment. Applying a single-turn method like GRPO directly to $\tau$ does two wrong things:

1. It computes the importance ratio over *all* tokens, including environment observations the policy had no hand in producing.
2. It smears the terminal outcome reward over the whole trajectory, making long histories noisy.

FlowRL/FlowBalance is the principled correction.

## How it works

Given a batch of episodes for the same task:

1. **Terminal verification** labels each episode with an outcome score.
2. **Action masking** restricts the policy gradient and the KL-to-reference term to *policy-action tokens only*; observation tokens are masked out of both.
3. **Segmented targets.** Each episode is split into training segments. A **fixed group offset** per episode and **per-action-token weights** propagate the episode-level target into the segment losses without re-normalising mid-episode.
4. **FlowRL** uses terminal outcomes alone. **FlowBalance** adds a guidance term that is *held fixed* across the update (i.e. not differentiated through), which stabilises training when outcomes are sparse.

On finite interaction trees with fixed dynamics and terminal scores, the paper proves:
- an exact improvement identity for the ideal outcome-only target,
- a quadratic bound on outcome degradation in the residual guidance misalignment, and
- explicit accounting for the effect of episode segmentation on gradient variance.

## Why it matters

- Converts GRPO's single-turn design into a multi-turn-ready recipe without switching to actor-critic.
- Concrete wins across eight model × environment settings on ALFWorld and AppWorld at matched compute; the flow variant leads every comparison.
- FlowBalance in particular rescues AppWorld settings where competing baselines *collapse* (terminal-only signal is too sparse).

## Gotchas & tricks

- Action masking is not optional — without it, environment tokens drift the policy toward reproducing observations, which looks like mode collapse on a few tasks.
- FlowBalance's guidance term must be frozen per update, not jointly optimised, to match the theoretical bound.
- Segment length is a meaningful hyperparameter: short segments cut variance but raise the number of offsets to track; the paper uses fixed segments per task family.
- Reported gains are at matched *training budget*; at matched *sample budget* the gap narrows — flow methods spend more on full episodes.

## Sources

- Paper: *Multi-Turn FlowBalance: Outcome-Grounded Self-Improvement for Interactive Agents* — Panaganti, Huang, Mi, Liang — Tencent Hunyuan, 2026 — [arXiv:2612.48151](https://arxiv.org/abs/2612.48151)
