# ClickWise
*Depth — a GUI-grounding benchmark that tests actionability, not just target presence.*

**TL;DR:** 3,473 instruction-screenshot pairs across 97 real applications that test whether an agent clicks only when a target is **visible, reachable, and enabled** — and refuses otherwise. GUI-specialized models happily click greyed-out buttons; a training-free decomposition, **Ground-then-Judge**, raises the 15-model average from 55.9 → 75.4.

**Prereqs:** [README](./README.md), [agents/README.md](../agents/README.md)
**Related:** [livecodebench](./livecodebench.md)

---

## What it is

A GUI-agent benchmark focused on the **refusal** case: when the right answer is "don't click." Prior GUI-grounding benchmarks measure accuracy only on present targets; ClickWise measures whether the agent recognizes that a present-but-disabled target (greyed-out, blocked by a modal, requiring a prior action) should **not** be clicked.

## How it works

- **3,473 instruction-screenshot pairs** drawn from 97 real applications (desktop, mobile, web). Each pair has an instruction + a screenshot and one of three ground-truth states:
  1. **Clickable** target visible and actionable — correct answer is the coordinates.
  2. **Blocked** target visible but not actionable (disabled, covered by modal, needs prior step) — correct answer is refuse.
  3. **Absent** target not on screen — correct answer is refuse.
- Scoring is uniform across the three cases: refusal on a clickable target is as bad as a false click on a blocked target.
- **Ground-then-Judge.** A training-free decomposition: first localize the target with any grounding model, then separately *judge* whether the localized target is actionable. The judge is prompted to check for enabled state, visibility, and preconditions.

### Headline numbers

- GUI-specialized models refuse **missing** targets (absent case) but almost never refuse **blocked** targets — they click them cheerfully.
- Ground-then-Judge raises average score across 15 models from **55.9 → 75.4** with no training.

## Why it matters

- Closes a well-known blind spot in GUI-agent benchmarks. Real UIs are full of disabled buttons; an agent that can't distinguish *interactable* from *present* will cheerfully destroy state (submit the half-filled form, re-charge the card).
- Grounding and judgment being separable at inference means platforms can bolt a judge onto an existing grounding model cheaply.

## Gotchas & tricks

- The judge inherits whatever biases the underlying model has about UI patterns — platforms with unusual disabled-state conventions (e.g. app-specific low-contrast grays) can fool it.
- 97 apps is broad but not exhaustive; novel app patterns won't be covered.
- "Refusal" as a first-class action requires the agent harness to expose it; some harnesses force a click.

## Sources

- Paper: *ClickWise: From Target Presence to Actionability in GUI Grounding* — Jang, Ryu, Yang, Park (KAIST, Kyung Hee), 2026 — [arXiv:2612.11116](https://arxiv.org/abs/2612.11116)
