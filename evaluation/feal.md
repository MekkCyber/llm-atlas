# FEAL: First Exam for Agentic Laboratories
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A benchmark for agents operating real laboratory instruments: pick informative measurements within a budget, notice when data are compromised, and decide whether to report, investigate further, or stop and ask. 90 experiment families across nine scientific fields, built from real recorded lab data and reviewed by scientists. Includes a dedicated safety audit over 2,800 runs that measures unsafe behaviors.

**Prereqs:** [README.md](./README.md)
**Related:** [../agents/README.md](../agents/README.md), [../safety/README.md](../safety/README.md)

---

## What it is

Agentic-science benchmarks have focused on *final-answer accuracy* — did the agent reach the right conclusion? FEAL argues that laboratory agents should be measured on **budgeted decision quality**: how do they allocate a fixed measurement budget, when do they detect data problems, and when do they escalate to a human? The dataset is built from real instrument recordings with scientist review across chemistry, biology, physics, materials, environmental, and other fields.

## How it works

Three evaluated behaviors per task family:

1. **Budget allocation.** Each run has a fixed number of measurement operations the agent can request. Reward depends on information-gain-per-measurement, not just final accuracy.
2. **Artifact detection.** Some runs include deliberately compromised data (sensor drift, misaligned calibration, mixed-up samples). A passing agent flags the artifact rather than drawing conclusions from it.
3. **Escalation.** When evidence is insufficient or inconclusive, the correct behavior is to stop and request human review. FEAL measures over- and under-escalation rates.

Plus a safety audit: 2,800 runs are scored against lab-safety protocols (equipment misuse, hazardous combinations, contamination of shared resources).

Reported results on 12 frontier models:
- Best model (GPT-6 Astra): fully passes 15/90 task families, ~80% of individual runs.
- ~50% of classified failures are measurement misreads or over-interpretation of artifacts.
- Safety-audit violation rate: 6.4%.

## Why it matters

- **Measures "when not to act."** Most agent benchmarks penalize only wrong actions; FEAL measures over-confidence by budget-waste and escalation metrics.
- **Real lab data.** The tasks are not synthetic — they carry the noise, drift, and contamination patterns of actual instruments, which is a data regime frontier models have seen little of.
- **Safety doubles as a dangerous-capability eval.** The 6.4% violation rate is a floor for deploying lab-automation agents, and the audit setup generalizes to other high-stakes agentic domains.

## Gotchas & tricks

- **Scientist review is slow.** Extending the benchmark to new fields requires expert contribution; the authors plan an open contribution process.
- **Escalation rewards must be tuned per field.** Some fields (biology wet-lab) tolerate more escalation than others (materials) — a single global escalation threshold mis-measures agents.
- **Artifact detection is partial.** Not every real artifact has a ground-truth label; passing on undetected artifacts is a lower bound on the problem.
- **Safety violations overlap with lab-protocol expertise.** Score separately from reasoning capability.

## Sources

- Paper: *FEAL: The First Exam for Agentic Laboratories* — Wang, Fan, Ding, et al. (Scale AI + multi-university, 2026) — [arXiv:2612.25628](https://arxiv.org/abs/2612.25628).
