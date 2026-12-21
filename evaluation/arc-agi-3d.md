# ARC-AGI-3D
*Depth — a 3D physics-based benchmark for executing tasks from abstract goals, with a dedicated emergency-task split.*

**TL;DR:** 12 scenes, 5 domains, 48 tasks. Each task has an abstract goal (e.g. "set the dinner table"), multiple independent variants, and shared scenes so generalization can be measured without re-authoring environments. A separate *emergency* track perturbs the scene into a hazardous state (fire, flood, gas leak) and times the agent's recovery. Top tested agent reaches 45.8% on independent variants vs 88.1% for humans; emergency tasks remain largely unsolved — 4 of 240 solved.

**Prereqs:** *(none)*
**Related:** [../agents/README.md](../agents/README.md) · [../multimodal/README.md](../multimodal/README.md) · [../safety/safety-case.md](../safety/safety-case.md)

---

## What it is

A physics-based agent benchmark introduced by Chen et al. (InfRec + academic consortium, 2026). The core design question is whether frontier VLMs-with-tools can infer a plan from an *abstract* goal in a simulated 3D world, rather than following a decomposed instruction list.

- **Scenes.** 12 physics-based scenes that each support many tasks (kitchen, lab, living room, warehouse, etc.). Shared scenes let the benchmark distinguish "learned this scene" from "learned this task."
- **Domains.** 5 high-level domains: domestic, industrial, scientific, safety-critical, social.
- **Tasks.** 48 tasks, each with multiple *independent variants* (object placement, initial state, goal phrasing). Independent variants let the benchmark score robustness without overfitting to a single instantiation.
- **Emergency track.** 240 instances where the scene is placed into a hazardous initial state; the agent must recognize the hazard from its abstract observation and act.

## How it works as an LLM eval

- **Input.** A scene rendered as RGB (and optionally depth) plus a short abstract-goal sentence.
- **Output.** A sequence of actions through the scene's action space (move, pick, place, manipulate), optionally with a plan rationale.
- **Grading.** Scene-state checks (`goal_predicate(state) == True`). Safety-violation checks for the emergency track.
- **Metrics.**
  - Pass rate on *independent variants* (headline — 45.8% top agent).
  - Human reference rate (88.1%).
  - Emergency pass rate (4/240 = 1.7% top agent).

## Why it matters

- **Isolates goal-abstraction from perception.** Shared scenes + varied goals lets the field compare vision-language reasoning on top of the same visual input.
- **Measures a real embodied-agent gap.** Scripted agent benchmarks mostly measure plan execution; ARC-AGI-3D measures plan *inference* from abstract goals, which is the step frontier agents actually struggle on.
- **Emergency track is a safety eval.** The 4/240 number is a sharp target: agents that look competent on routine tasks still fail at hazard recognition and intervention, which is directly relevant to deployment in homes and labs.

## Gotchas & tricks

- **"Top agent 45.8%" is a frontier aggregate.** Individual agents vary substantially by domain; expect large per-domain deltas.
- **Human baselines are not all-humans.** The 88.1% is from trained operators; naive humans would score lower. Treat it as a soft ceiling, not an unassisted human reference.
- **Scene realism bounds generalization.** Simulated physics has artifacts; agents that overfit to simulation idioms may regress in real deployments.
- **Emergency pass rate is binary and small.** With only 240 instances, single-task success changes the number by ~0.4 pp. Report problem-level breakdowns, not just aggregate.

## Sources

- Paper: *ARC-AGI-3D: Benchmarking Task Execution from Abstract Goals in Simulated 3D Environments* — Chen, Liang, Wang, Ma, Lao, Lin, et al., InfRec + multi-university, 2026, [arXiv 2612.28817](https://arxiv.org/abs/2612.28817).
