# Playbook Internalization
*Depth — externalize behavioral strategies as privileged SFT input, then withdraw them for an RL pass so the agent internalizes them.*

**TL;DR:** Pure outcome-reward RL on long-horizon agent tasks is slow — the agent has to discover good multi-step strategies from scratch via credit assignment. Bowerbird (long-horizon visual coding) uses a two-stage curriculum: strategies are evolved from step-level feedback into a reusable *playbook*, fed as a privileged input during SFT, then **removed** at RL time so the agent must reproduce the playbook's behavior from its own weights. Reports +18.8% overall score over outcome-only RL, with 31.8% fewer tokens and 32.2% fewer turns.

**Prereqs:** [../post-training/reasoning/prm.md](../post-training/reasoning/prm.md), [../post-training/grpo.md](../post-training/grpo.md)
**Related:** [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md), [../post-training/rlvr.md](../post-training/rlvr.md)

---

## What it is

A curriculum trick for long-horizon agent RL. Three ingredients:

1. A dense **step-level reward** that credits intermediate progress (checks passed), penalizes regressions, and prices in turn/token cost.
2. A **playbook** of behavioral strategies, evolved from the step-level feedback by keeping only revisions whose average score improves on validation.
3. A **two-phase training** schedule: privileged SFT where the playbook is visible, followed by RL where the playbook is gone.

The agent is thus *shown* the strategies explicitly, then forced to run without that crutch — internalizing them into its weights.

## How it works

```
Phase 0 — playbook evolution
    for many rollouts:
        rollout → step-rewards → extract candidate strategy
        validate: does adding this strategy improve average score?
        if yes, add to playbook; else discard

Phase 1 — privileged SFT
    train: p(action | state, playbook)
    the playbook is in-context; the student can copy from it

Phase 2 — RL without playbook
    train: p(action | state)        [playbook REMOVED]
    reward: dense step reward
    the student must now reproduce the playbook behavior from its own weights
```

The playbook evolution is *not* a weight update — it's a text-level, validation-gated accumulation of strategies. That makes Phase 0 cheap and iterable.

## Why it matters

Outcome-only RL on multi-step agent tasks is the hard case for credit assignment: a trajectory that succeeds despite several wasted turns gets the same reward as a lean one. Bowerbird's step-reward + playbook stack is one of the first recipes that:

- extracts step-level signal cheaply from executable visual checks (did the rendered HTML pass the test?),
- turns that signal into a *reusable, evolving* text artifact (the playbook), and
- internalizes it by withdrawal rather than keeping it as a crutch at deployment.

For any agent domain with cheap executable verifiers (code, spreadsheets, forms, rendered output), this is a plausible template.

## Gotchas & tricks

- Playbook growth needs validation gating — unbounded growth makes the SFT context unwieldy and the RL "withdrawal" less effective.
- Step-reward design must price in cost (tokens, turns), not just progress; otherwise the agent learns a verbose, regressing policy that still eventually passes.
- The playbook-visible → playbook-absent gap is where the real learning happens. If the gap is too small (model ignores the playbook even when present), the trick degenerates to vanilla SFT+RL.

## Sources

- Paper: Bowerbird: Evolving and Internalizing Behavioral Strategies for Long-Horizon Visual Coding — Hai-Long Sun, Chenglei Wang, Jingdong Chen, Han Peng et al. — arXiv:2611.37943 — [AlphaXiv](https://www.alphaxiv.org/abs/2611.37943)
