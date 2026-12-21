# Recursive Self-Improvement (Recurva protocol)
*Depth — a nested-loops protocol that turns recursive self-improvement into a controlled, sealed-eval experiment.*

**TL;DR:** *Recursive self-improvement* (RSI) is usually discussed as an aspiration. Recurva (Wang et al., 2026) proposes it as a concrete experiment: an *inner loop* in which the system edits itself and re-runs against visible feedback, and an *outer loop* that audits whether the edit actually improved held-out capability, with the held-out set sealed from the inner loop. An A/B-ready retention rule makes it easy to detect the canonical failure mode — the inner loop overfitting to visible feedback.

**Prereqs:** [../post-training/_rl.md](../post-training/_rl.md)
**Related:** [../post-training/rl-prompt-curation.md](../post-training/rl-prompt-curation.md) · [../evaluation/livecodebench.md](../evaluation/livecodebench.md)

---

## What it is

A protocol for designing, running, and debugging RSI loops without fooling yourself. Introduced in Wang et al., *Recurva: Explicit Recursive Self-Improvement via Nested Loops* (2026).

RSI in the loosest sense is any procedure where a system modifies itself to improve its own performance on a task. The scary and the interesting versions of RSI both share the same shape: a *measurement* of capability, an *edit step* that proposes a change, and a *decision rule* that keeps or rolls back the edit. What differs between serious and trivial RSI is whether the measurement is honest and the edit space is non-trivial.

Recurva fixes the measurement side by requiring two separated loops.

## How it works

- **Inner loop.** The system proposes changes to itself (prompt, scaffold, harness code, weights via an inner trainer) and evaluates them on a *visible* feedback set. Each inner step keeps or rolls back based on visible feedback only.
- **Outer loop.** Periodically evaluates the current system on a *sealed* held-out set that the inner loop cannot read. Only the outer-loop metric counts for "did RSI succeed."
- **Retention rule.** Inside the inner loop, the rule for deciding whether to keep a proposed edit is a configurable policy — ablatable via A/B, so one can test "keep if visible score up" vs more conservative rules.
- **Debuggability.** The protocol is written so that every edit, its visible delta, and its outer-loop outcome are logged. Divergence between inner-loop visible gain and outer-loop sealed gain is the diagnostic that identifies inner-loop overfitting.

The structural constraint is that the inner loop *never* sees the held-out set — not as test cases, not as summary statistics. This is what distinguishes "RSI as experiment" from "RSI as benchmark gaming."

## Why it matters

- **RSI becomes measurable.** Before Recurva, RSI reports were often indistinguishable from inner-loop overfitting on visible feedback. The sealed held-out set isolates the real question.
- **Named failure mode.** The A/B on retention rules exposes *inner-loop overfit to visible feedback* as the dominant failure, with a cheap test.
- **Reproducibility.** A fixed held-out set + logged inner-loop state turns "we tried RSI" into a reproducible pipeline.
- **Concrete numbers.** Applied as a case study to Harness 2 on CyberGym, reproduction rate rises from 28.47% to 42.87%; on Harvey LAB the gain is not significant — honest about where RSI works and where it doesn't.

## Gotchas & tricks

- **Sealing is harder than it looks.** If the held-out set is drawn from the same distribution as the visible set and the inner loop can query that distribution, leakage happens through feature choice even without direct access. Prefer held-out sets with structural novelty, not just fresh instances.
- **Retention rules are the real lever.** Many "RSI improvements" reported in the literature can be reproduced by a simple "keep if better on visible" baseline; the protocol's A/B on retention makes this visible.
- **Outer-loop cadence matters.** Running the outer evaluation too often lets the inner loop fit to its rhythm; too rarely and you miss regressions. Fixed cadence tied to compute budget is simplest.
- **RSI gain != capability gain.** Harness-level RSI improves a *scaffold*, which can mask underlying model limits. Separate "the scaffold got better" from "the model's underlying capability moved."

## Sources

- Paper: *Recurva: Explicit Recursive Self-Improvement via Nested Loops* — Wang, Ran, Fan, Yu, Xu, Yuan, Liu, Guo et al., LARK/HKUST(GZ), 2026, [arXiv 2612.29132](https://arxiv.org/abs/2612.29132). CyberGym and Harvey LAB case studies.
