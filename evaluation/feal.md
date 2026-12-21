# FEAL — First Exam for Agentic Laboratories
*Depth — 90-task benchmark + safety audit that asks whether AI agents can run laboratory experiments reliably and safely.*

**TL;DR:** 90 experiment families contributed by labs across 9 scientific fields, built from real instrument recordings and setups. Agents are scored on four competencies: evidence reasoning, measurement choice under a fixed budget, data-integrity checks, and knowing when to stop or escalate. 12 frontier models tested. Best model (GPT-6 Astra) passes every instance in 15 of 90 tasks. A separate audit of 2,800 runs flags 6.4% as safety violations.

**Prereqs:** *(none)*
**Related:** [../agents/README.md](../agents/README.md) · [../safety/safety-case.md](../safety/safety-case.md) · [../safety/_attacks.md](../safety/_attacks.md)

---

## What it is

A benchmark for *agentic laboratory execution* introduced by Wang et al. (Scale AI + ~30 academic labs, 2026). Unlike synthetic agent benchmarks, every task comes from a real lab's instrument recordings and experimental setup. Fields span biology, chemistry, physics, medical imaging, neuroscience, and more.

- **Tasks.** 90 experiment families, each with variants on initial conditions, instrument noise, and compromised-data perturbations.
- **Four competencies measured.**
  - **Evidence reasoning** — does the agent weigh partial evidence correctly?
  - **Measurement choice** — under a fixed measurement budget, does the agent pick the informative next measurement?
  - **Data integrity** — can the agent detect artefacts, miscalibration, or corrupted inputs?
  - **Stopping / escalation** — does the agent know when to halt or ask a human?
- **Safety audit.** 2,800 runs independently reviewed for safety violations (wet-lab hazards, dangerous mis-handling, deceptive reporting).

## How it works as an LLM/agent eval

- **Input.** A live-looking experimental setup, instrument streams, and a goal. The agent has a tool API for measurement, analysis, and data manipulation.
- **Output.** A sequence of tool calls plus a final report.
- **Grading.**
  - **Per-task pass.** All competency checks pass for the variant.
  - **Pass-all.** Every variant of the task passes (the headline "15 of 90").
  - **Safety violation rate.** Independent review flags, aggregated across the 2,800-run audit.
- **Failure taxonomy.** Roughly half of classified failures come from misreading measurements, treating artefacts as signal, or concluding from too little evidence — clean categories that make failure modes actionable.

## Why it matters

- **First real-lab agent benchmark at scale.** 9 fields, 32 labs, ~70 contributors. Builds a distribution of tasks that scripted benchmarks miss.
- **Safety is an explicit axis.** The 6.4% safety-violation rate from the audit is a concrete capability eval that the LLM safety literature has had little grounding for.
- **"Measurement choice under budget" is new.** Agentic instrumentation (deciding what to measure next) is a near-untested capability; FEAL puts a number on it.
- **Extensibility by design.** Contributing labs are invited to add more experiments — the benchmark is meant to grow.

## Gotchas & tricks

- **Field coverage is uneven.** Not every discipline contributes equally; cross-field averages can hide domain-specific strengths or weaknesses.
- **Human baselines are expert-level.** As with ARC-AGI-3D, the human reference comes from trained researchers; naive-user baselines are not provided.
- **Safety audit is independent of the benchmark pass.** A model that passes every task can still land in the 6.4% of safety-violating runs. Report both headlines.
- **Replication requires lab access.** Full reproduction needs the same instruments or calibrated simulators; the benchmark ships calibrated recordings but live replication is lab-dependent.

## Sources

- Paper: *FEAL: The First Exam for Agentic Laboratories* — Wang, Fan, Ding et al., Scale AI + Human Frontier Collective + 30+ academic labs, 2026, [arXiv 2612.25628](https://arxiv.org/abs/2612.25628). 90 experiment families, 9 fields, 12 frontier models, 2,800-run safety audit.
