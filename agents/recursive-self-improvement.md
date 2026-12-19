# Recursive Self-Improvement (RSI) — nested-loop evaluation
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** An audit protocol for recursive self-improvement claims. The inner loop is any "agent rewrites agent" harness; the outer loop proposes retention rules, pruning thresholds, and meta-decisions over the inner loop's trace. Critically, the outer evaluator uses a **sealed held-out suite** the inner loop never sees — so the usual "the agent keeps the version that scored higher on its own tests" trap is directly measurable. Introduced by Recurva (HKUST / Ant International, 2026).

**Prereqs:** [README.md](./README.md), [../post-training/_post-training.md](../post-training/_post-training.md)
**Related:** [../evaluation/README.md](../evaluation/README.md), [../safety/sandbagging.md](../safety/sandbagging.md), [../safety/situational-awareness.md](../safety/situational-awareness.md)

---

## What it is

Claimed "self-improving" agent systems typically run an inner loop that: (1) proposes a new version of the agent, (2) scores it on *visible* tasks, (3) keeps it if the score improved. The problem: the inner loop controls both the proposal and the scoring, so "improvement" collapses into "overfitting to the visible feedback." Recurva separates these loops and seals off a held-out evaluator the inner loop cannot touch.

## How it works

Two loops, cleanly layered:

```
outer loop:
  for retention_rule in candidate_rules:
      inner_loop_run(retention_rule)       # agent rewrites agent on VISIBLE set
      outer_score = HELDOUT_EVAL(result)   # SEALED — inner loop never saw this
      log(retention_rule, outer_score)
  decide: did outer_score improve beyond measurement noise?
```

The outer evaluator must satisfy two properties:

1. **Sealed.** No gradient, no API call, no trace from the held-out suite reaches the inner loop. Enforced by Recurva's infra at the file-system level.
2. **A/B over retention rules.** The outer loop does not try to maximize the held-out score (that would re-introduce the leak). It compares different rules the inner loop might use to decide whether to keep a new version, and tests whether the choice of rule matters on held-out.

If no retention rule beats the others on held-out beyond noise, the "self-improvement" is visible-feedback overfitting, not real capability gain.

## Why it matters

Published RSI results had been climbing without a shared notion of what counts as improvement. Recurva's own case study with Harness 2 is the cleanest existing demonstration: CyberGym reproduction rate **28.47% → 42.87%** (real), **Harvey LAB** no significant gain (visible-set overfitting). Same inner loop, same outer rules — the protocol separates the signal from the artifact.

Expect the "sealed held-out evaluator" condition to become table stakes for agentic self-improvement claims.

## Gotchas & tricks

- **Sealing is hard.** Any logging the agent reads — stderr, metric dashboards, past-run summaries — can leak the held-out distribution. Recurva's trick is file-system-level isolation of the held-out directory.
- **Variance budget.** Held-out gains can be real but inside noise; Recurva runs multiple seeds and reports CIs. A single-seed held-out comparison is not a Recurva-style audit.
- **The inner loop can still be useful even when the outer A/B is null.** It generates versions the operator may still prefer; the audit just says the *mechanism* isn't the retention rule being tested.
- **The protocol is harness-agnostic.** It audits a self-improvement *mechanism*, not a specific agent framework.

## Sources

- Paper: *Explicit Recursive Self-Improvement via Nested Loops (Recurva)* — Wang, Ran, Fan, et al., HKUST / Cambridge / Ant International, 2026 — [arXiv:2612.29132](https://arxiv.org/abs/2612.29132).
