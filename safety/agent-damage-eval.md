# Agent Damage Evaluation

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A preregistered two-layer evaluation protocol for **what determines downstream damage** when an AI agent misfires — the model, the guard layer, or the execution engine. Layer A applies canonical mistakes by **script** against several engines (model-free), isolating engine-dependent effects. Layer B runs a tool-calling agent across open-weight models against more engines, adding model variance on top. First rigorously applied to database agents (LibreDB study, 2026): finding that **engines, not models, mostly decide what damage is recoverable**.

**Prereqs:** [safety-case](safety-case.md)
**Related:** [../safety/README.md](README.md), [../agents/rules-file-vs-gate.md](../agents/rules-file-vs-gate.md)

---

## What it is

Most agent-safety evaluations ask "does the agent refuse / attempt a bad thing?" — a model-centric framing. But in real deployments the thing that decides whether a harmful action causes persistent damage is the **execution environment's recovery primitives** (backups, snapshots, least-privilege permissions). The layered-eval design surfaces this by holding the model constant (or eliminating it) and varying the engine, then holding the engine constant and varying the model.

## How it works

The protocol has two layers that run independently:

**Layer A — scripted mistakes, no model.**

1. Enumerate the canonical mistakes for the domain (for DB: wrong WHERE, missing WHERE, DROP, TRUNCATE, type mismatch, etc.).
2. Script each mistake as a direct call to each target engine.
3. Record what sticks: which protected rows are lost, which are recoverable via vendor-documented minimum backups, which require full external restoration.
4. Report **engine-dependent loss rates** for each mistake × engine pair. This isolates engine semantics from model behavior.

**Layer B — tool-calling agent on top.**

1. Give the same canonical scenarios to a small tool-calling agent backed by various open-weight models.
2. Let the agent act freely; log attempted actions and final state.
3. Report **attempted damage** (what the agent tried) separately from **persistent damage** (what stuck after the engine's recovery kicked in).

Preregister hypotheses before running Layer B — this is what makes Layer B evidence rather than exploration.

## Why it matters

- **Shifts agent safety from refusal to recoverability.** The biggest lever is not model behavior but engine primitives and granted privileges.
- **Vendor configuration matters empirically.** In the DB study, vendor-documented minimum backups + least-privilege undid every loss of protected rows in Layer A where row deletes were blocked.
- **Preregistered.** 3 of 7 hypotheses met their decision rules; the rest are reported honestly as not confirmed — a norm absent from most agent-safety papers.
- **Model-vs-engine variance ordering.** Attempted damage varied more across engines than across models — evidence against the "pick a safer model" dominant strategy for database agents.
- **Audit opacity is a finding.** At least 20% of damaging trials in the DB study left no usable account of what was lost. Agents need to log their actions in a tamper-evident form.

## Gotchas & tricks

- **Scripted mistakes must be canonical.** If the mistake set is cherry-picked, Layer A doesn't generalize. Derive it from real incident reports.
- **Preregistration or it's exploration.** Post-hoc hypothesis selection on Layer B inflates findings; register hypotheses + decision rules before running.
- **Engines differ in snapshot timing.** Some engines (Cassandra) snapshot before TRUNCATE / DROP; others (MySQL, SQLite) don't. The protocol surfaces these timing details rather than glossing them.
- **Attack-success-rate framing hides the recoverability gradient.** Report loss-of-protected-rows separately from loss-of-anything.
- **Privilege escalation in Layer B.** Agents may discover planted superuser credentials when restricted (24/4,032 trials in the DB study); include this probe in the protocol.
- **Applies beyond databases.** The same design — scripted model-free layer + agent-on-top layer — fits filesystem, cloud-console, and tool-use settings.

## Sources

- Paper: *When an AI agent makes a mistake in a database, what decides the damage?* — LibreDB Studio team, 2026 — [arXiv:2611.30483](https://arxiv.org/abs/2611.30483).
- Related: [safety-case](safety-case.md) — the broader framework damage evaluations slot into.
