# Finance Last Exam
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A benchmark of **28 long-horizon financial tasks** with **1,346 individual checks**, of which **89 are hard gates** (checks whose failure invalidates the whole brief), spanning five verticals and seven global + China markets. Tasks were authored with senior financial practitioners. Frontier agents are evaluated with a blind three-model jury. Introduces hard-gate scoring as a model of *senior review in practice*.

**Prereqs:** None.
**Related:** [dejavubench.md](./dejavubench.md)

---

## What it is

Most agent benchmarks score step-level correctness or final-answer match. Finance Last Exam models the real failure mode of financial deliverables: a senior reviewer rejects the whole brief when any single "hard gate" check fails — a wrong regulatory interpretation, a mis-signed cashflow, a fabricated counterparty — regardless of how many other checks passed.

## How it works

- **28 tasks, five verticals** (e.g. equity research, M&A, credit, treasury, risk) across seven markets (US, EU, UK, HK, mainland China, Japan, SG).
- **1,346 checks total; 89 hard gates.** Each check is a binary criterion authored by a senior practitioner. Hard gates are a labeled subset where failure invalidates the brief.
- **Blind three-model jury.** Each agent's output is graded by three frontier LLMs without knowledge of which agent produced it or which jurors agreed; final label is the majority vote.
- **Two task-style axes.** Tasks are tagged as *mechanical* (follow the spec: clean data, apply a formula) vs *judgment* (interpret, decide, defend).

## Why it matters

- **Hard gates sharply lower scores on terse briefs.** Standard "percent correct" would miss this; hard-gate scoring reveals that most frontier agents fail at least one critical check on most briefs.
- **Playbooks help.** Agents follow detailed instructions well — adding a step-by-step playbook raises scores materially. Judgment is weaker than execution.
- **Mechanical > judgment.** On mechanical tasks, agents approach practitioner quality; on judgment tasks, they fall far short. A quantified gap on a domain where it matters.
- **Agents still fall short of senior review** on most briefs — a sobering baseline for financial-agent deployments.

## Gotchas & tricks

- **Hard-gate weighting is the key design choice.** A gate rate that is too lax trivializes the benchmark; too strict collapses variance. The paper's 89-of-1,346 ratio (~6.6%) is a defensible default; new verticals should calibrate similarly.
- **Judge-vs-reality gap.** The blind three-model jury is a proxy for human senior reviewers. Where stakes matter, pair with sampled human review on the margin cases.
- **Market coverage matters.** Agents often over-perform on US tasks (training-data overrepresentation) and under-perform on China / APAC tasks. Report per-market as well as overall.
- **Mechanical / judgment split is useful across domains.** The template transfers: any practitioner-authored benchmark can tag its tasks by execution-vs-judgment and surface where agents are strong.

## Sources

- Paper: *Finance Last Exam: Can Frontier Agents Survive Senior Review on Practitioner-Built Financial Work?* — MiniMax finance team (Lu Zhang, Jihao Gu, Xiaoxu He, Yichen Wang, Hanbo Song et al.), 2026 — [arXiv:2612.10511](https://arxiv.org/abs/2612.10511).
