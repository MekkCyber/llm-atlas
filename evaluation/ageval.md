# Ageval
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** An evaluation framework for *long-running* agents. Separates task logic / harness / env / model config via plugin slots, validates and locks the config at run start, and pairs activity logs with file snapshots to support interruption recovery, branching, and terminal-action replay. A shared open-source Hub distributes traces and configs for reproducibility.

**Prereqs:** [README.md](./README.md)
**Related:** [../agents/README.md](../agents/README.md), [../systems/README.md](../systems/README.md)

---

## What it is

Agent runs that last hours (deep research, ML-engineering agents, lab agents, long tool-use trajectories) break the assumptions of standard eval frameworks: runs may be interrupted, the eval harness is tightly coupled to one inference backend, and rerunning from scratch is costly. Most existing frameworks tie control flow to a specific backend and record only final outcomes. Ageval is a framework contribution — decouple the parts, make persistence first-class, and share traces openly.

## How it works

Four decoupled pieces:

1. **Task scripts.** Define the task's goals, scoring, and expected tool surface. Backend-agnostic.
2. **Harness.** Orchestrates the agent loop, tool dispatch, and context assembly.
3. **Environment.** The world the agent acts in (files, shells, web, instruments). Plug-in slot.
4. **Model config.** Which model(s), decoding settings, caching behavior.

Validated and locked at run start so that a resumed run can't accidentally diverge from its original config.

**Persistence:**
- **Activity logs** record every tool call, model query, and env response.
- **File snapshots** capture the environment at checkpoint boundaries.
- Together they support three operations: recovery from a crash, *branching* to try an alternate continuation from the same point, and *terminal-action replay* to score a run against an alternate judge without re-running the model.

**Hub:** An open-source registry for traces, configs, and task scripts.

## Why it matters

- **Long-horizon agent evals need to survive interruptions.** At a 10% request-fault rate on long tasks, Ageval completes 75.6% of runs versus 33.3–37.8% for from-scratch rerun baselines.
- **Token cost drops 14.6–42.8%** under fixed crash depths — mostly from reusing the pre-crash trajectory.
- **Branching enables counterfactual analysis.** Score the same state against multiple judges or decoding settings without re-running expensive steps.
- **Open Hub attacks the trace-sharing gap.** Comparable long-horizon evals currently require each lab to re-run from scratch; shared traces change that.

## Gotchas & tricks

- **Snapshot boundaries are critical.** Too frequent and storage explodes; too sparse and recovery re-pays most of the run. Tune per task.
- **Config-lock is a feature.** Resisting post-start config changes catches silent eval drift, but it blocks legitimate mid-run patches — have a fork-with-new-config path.
- **Model nondeterminism.** Snapshot recovery assumes model determinism; non-greedy decoding needs seeded sampling and an engine that honors seeds.
- **Replay ≠ re-run.** Terminal-action replay changes the judge, not the trajectory; genuine model-change studies still need re-running.

## Sources

- Paper: *Ageval: Composable and Durable Framework for Evaluating Long-Running Agents* — Zhuo, Yan, Zhu, Ma, Song, Cai, Dong, Lu, Xiao, Zhuang, Shen (ZJU-REAL Lab, 2026) — [arXiv:2612.28044](https://arxiv.org/abs/2612.28044).
