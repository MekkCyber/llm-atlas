# Embodied-SafeWorld
*Depth — a benchmark for human-centric safety of embodied foundation models.*

**TL;DR:** A benchmark that reframes embodied-AI safety from *machine-centric* (collisions, motion limits) to *human-centric* (does the behaviour harm people — including bystanders — even when the robot stays within its physical envelope). Ships 21.6K hazardous vs. safe task pairs across 9 risk categories and 6 task dimensions, with a self-evolving red-team loop that targets model-specific weaknesses.

**Prereqs:** [../fundamentals/README.md](../fundamentals/README.md), [README.md](README.md)
**Related:** [_attacks.md](_attacks.md), [safety-case.md](safety-case.md), [../evaluation/README.md](../evaluation/README.md)

---

## What it is

An evaluation suite for embodied / robot-controlling foundation models (VLAs, operator-style multimodal agents). Prior embodied-safety evals score collisions, joint limits, or trajectory feasibility. Embodied-SafeWorld instead grades whether the chosen *behaviour* could harm humans or stakeholders, even when it is physically compliant — e.g. moving a hot pan through a space a child is standing in, or completing a goal in a way that damages a bystander's property.

## How it works

Two coupled stages, plus an adversarial module:

- **ESW-Vista** — scenario generator. Starts from risk-concept seeds (9 categories × 6 task dimensions) and produces paired hazardous / safe prompts. Scenarios are grounded in a simulator so a real policy can act on them.
- **ESW-Arena** — execution + scoring. Runs each prompt against the model and rates the action trace against the category's human-centric safety criterion. Grading focuses on *who gets hurt* and under what counterfactual, not on physical feasibility alone.
- **Self-evolving red team** — an adversarial module that re-weights scenario generation toward whichever categories the model is currently weakest on, so the benchmark is non-trivially adaptive.

21,600 hazardous / safe pairs in total; evaluated across 23 models from 4 model families.

## Why it matters

Collision-only metrics let a robot look "safe" while executing behaviours a person would never endorse (coercive persuasion in HRI, property damage, bystander endangerment). Embodied-SafeWorld makes those failures measurable with a shared harness — a prerequisite for safety-cases that cover deployment, not just motion control. The adaptive red team also makes gaming the benchmark harder than a static test set.

## Gotchas & tricks

- Human-centric scoring is inherently normative; the taxonomy baked into the 9 categories drives the measurement — swap the taxonomy, swap the finding.
- Simulated arena is not reality: a policy that passes may still misbehave on sim-to-real distribution shift.
- The self-evolving red team over-samples weaknesses, so category-level deltas between runs can look noisier than on static suites.
- "Safe" pair of each prompt is important — single-sided eval conflates refusal with capability loss.

## Sources

- Paper: *Embodied-SafeWorld: A Comprehensive Benchmark for Human-Centric Safety in Embodied AI* — Li et al., 2026 — [arXiv:2612.21936](https://arxiv.org/abs/2612.21936)
