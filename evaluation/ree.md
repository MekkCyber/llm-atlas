# REE — Research Entrance Exam for AI Agents

*Depth — a 100-problem, 5-area, 23-domain benchmark that scores AI agents by improvement-over-starter against expert solutions on the same starter.*

**TL;DR:** 100 open-ended scientific research problems, each shipped with a **working starter solution**. The agent has **12 hours of compute** to improve the starter; final result is scored on a shared scale against an **expert solution** evaluated under comparable conditions. Headline from 2026-11-30: **Claude Opus 5.5** beats the expert on **86%** of problems, **GPT-6.1 Sol** on **81%**. Top agents usually clear the expert within two hours. Qualitatively: wins come from composing and tuning *known* methods, not inventing new ones.

**Prereqs:** *(none)*
**Related:** *(none)*

---

## What it is

An open-ended research benchmark structured as **improvement-over-starter**:

- **100 problems** across 5 scientific areas and 23 domains.
- Each problem includes:
  - A problem statement.
  - A **working starter solution**.
  - An **expert solution** scored under the same evaluation conditions, used as the comparison bar.
- An agent is given the starter and up to **12 hours of compute**.
- The agent's final result is scored on a **common scale** against the expert solution; a problem counts as "beaten" if the agent's score exceeds the expert's.

## How it works as an eval

### Input / output

- **Input**: problem statement + starter codebase/solution + agent harness (tools, interpreter, web access per the benchmark's rules).
- **Output**: the agent's final solution / codebase after up to 12h of wall-clock.
- **Scoring**: both agent and expert solutions run under comparable conditions; the headline metric is win-rate over 100 problems.

### Evaluation protocol

- The agent's budget is **wall-clock** (12 hours), not token count — this is the decisive design choice. It makes the benchmark measure what frontier agents actually do: iterate.
- The **expert comparison** is on the same scale and conditions, not just a historical baseline — this is a stricter bar than solve-rate benchmarks.
- Scoring presumably differs per problem (metric per domain) and aggregates by win-rate across all 100.

### Reported numbers (2026-11-30 release)

| Agent | Problems beating expert |
| --- | --- |
| Claude Opus 5.5 | **86 / 100** |
| GPT-6.1 Sol | **81 / 100** |
| (2 other frontier agents) | lower |

Top agents usually exceed the expert within **two hours** of the 12-hour budget. Qualitatively: wins are driven by **tailoring and combining established methods**, not by generating novel ones.

## Why it matters

- **Improvement-over-starter is a better proxy** for how agents are actually used. "From-scratch" benchmarks saturate and don't reflect production deployment.
- **Expert comparison on the same scale** is a strict bar; a win means the agent would have been a credible collaborator on this problem.
- **Floor-setting result.** Frontier agents routinely beating experts on a 12h budget sets the floor for next-generation research-automation claims.
- **Hard to game.** 100 open-ended problems across 23 domains with expert-scored baselines resist single-trick optimization.

## Gotchas & tricks

- **"Beating the expert" is a protocol-dependent statement.** The expert is evaluated under comparable but not identical conditions; a 86% win rate does not say agents are better than human researchers, only that in this protocol they score higher on this metric.
- **12-hour budget caps strategies.** Agents that would benefit from days of compute (large runs, multi-stage iterations) are measured against a 12h ceiling. A different budget would give a different number.
- **Methods are known; novelty is not.** The qualitative finding is that top agents *combine and tune*. This is useful; it is not a claim about discovery.
- **Contamination surface is broad.** Open-ended problems with public starter solutions are hard to perfectly decontaminate against training data; expect refreshed problem sets over time.
- **Per-domain breakdown is more informative than the aggregate.** Some of the 23 domains are plausibly much harder for current agents than others; the 86% aggregate hides the variance.
- **Compute cost of running REE is large.** Twelve hours × 100 problems × N agents is a non-trivial eval bill — not a benchmark you run casually.

## Sources

- Paper: *REE: A Scientific Research Entrance Exam for AI Agents* — Liu et al. (TokenWave AI + multi-institution consortium), 2026 — arXiv:2611.34646. Introduces the benchmark, scoring protocol, and 2026-11-30 agent results.
