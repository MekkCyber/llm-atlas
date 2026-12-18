# Harness Self-Improvement
*Depth — letting an agent edit and hot-reload its own scaffolding during a long-running task.*

**TL;DR:** Most "agent self-improvement" work edits the model (SFT/RL on trajectories). *Harness self-improvement* edits the **scaffolding** around the model — tools, prompts, orchestration — while a task is still running, and hot-reloads the change without losing execution state. BOXBOX (Microsoft Research, 2026) is the canonical instance, evaluated on the new PerfRace long-running performance-optimisation benchmark.

**Prereqs:** [README.md](README.md), [../post-training/_post-training.md](../post-training/_post-training.md)
**Related:** [../systems/partial-rollouts.md](../systems/partial-rollouts.md), [../evaluation/README.md](../evaluation/README.md)

---

## What it is

A scaffolding-level analogue of RL post-training. Instead of learning a better *policy*, the system learns a better *harness*: which tools exist, how they are invoked, what the system prompt looks like, how sub-agents are orchestrated. The agent proposes harness revisions from its own trajectory and task feedback, the runtime hot-swaps them, and downstream performance on remaining tasks serves as the reward.

## How it works

Four components:

1. **Self-reflective harness API.** The harness exposes an edit surface (tool definitions, prompt templates, orchestration policies) the agent can read and modify.
2. **Hot-reload with state intact.** When a new harness version is accepted, the running task is not restarted. Checkpointing preserves intermediate variables, tool-call history, and partial outputs.
3. **Rolling verification.** Proposed revisions are scored by their effect on *later* subtasks, not on the trajectory that proposed them (avoiding overfitting to a single failure).
4. **Rollback.** Revisions that regress on the rolling window are reverted.

Compared to the three natural baselines (frozen harness, offline harness evolution, matched-budget harness scaling), BOXBOX reaches Speedup@4h = **1.70×** on PerfRace, vs. 1.54× for the strongest baseline.

## Why it matters

On long-horizon tasks the bottleneck is usually the scaffolding, not the weights: a model that cannot find the right tool, or is given a stale prompt, will underperform regardless of its RL post-training. Making the scaffolding first-class and learnable mid-task is an axis **composable with** model-weight post-training, not a substitute for it.

## Gotchas & tricks

- Harness edits that pass the rolling window can still regress on tasks outside that window — the verifier is the benchmark.
- Hot-reload requires careful state-schema stability; a harness revision that changes tool-argument shapes needs a migration step or it will crash the in-flight task.
- Attributing downstream gains to a *specific* edit is hard when multiple edits land close together; serialising edits one at a time is simpler but slower.
- The pattern composes with model-weight RL only if the harness edit surface is stable enough that the policy is not learning against a moving target.

## Sources

- Paper: *BOXBOX: Recursive Harness Self-Improvement for Long-Running Performance Optimization* — Tan, Jiang, Yang et al., 2026 — [arXiv:2611.09218](https://arxiv.org/abs/2611.09218)
