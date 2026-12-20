# ARC-AGI-3D
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A physics-based 3D benchmark where agents execute 48 everyday tasks across 12 simulated scenes from *abstract* goal instructions as well as *standard* explicit ones (96 variants total). Two tracks separate planning from control: a High-Level track that isolates decision-making, and a Native track that exposes low-level robot control across five simulated embodiments.

**Prereqs:** [README.md](./README.md)
**Related:** [../agents/README.md](../agents/README.md)

---

## What it is

Prior 3D agent benchmarks confound instruction-following, planning, and low-level control. ARC-AGI-3D disentangles them by pairing every task with two instruction forms — an abstract goal ("make the kitchen safe for a toddler") and a standard explicit instruction ("remove the knife from the counter and place it in the top drawer") — and by separating a planning-only track from a full-control track. The benchmark spans five everyday domains (home, kitchen, office, workshop, outdoor), 48 tasks, and four difficulty levels.

## How it works

Two evaluation tracks:

- **High-Level track.** Exposes an action API that abstracts away low-level control: the agent chooses discrete actions and the environment resolves the physics. Measures planning, instruction grounding, and visual understanding.
- **Native track.** Exposes 6-DoF control across five simulated robot embodiments. Autonomous robot evaluation is left as an open community effort; the paper verifies solvability via privileged-state replay.

Each task appears in both abstract and standard forms, so an agent's drop from standard to abstract is a direct measure of its instruction-grounding capability under ambiguity. Difficulty levels factor task complexity (number of sub-goals, environmental reasoning) and clutter.

Reported numbers: best agent solves 45.8% of High-Level variants vs humans at 88.1%. Emergency-response task family: 4/240 solved. Visual exploration helps agents recover from vague instructions but execution still degrades.

## Why it matters

- **Fills the 3D-execution gap.** 2D agent benchmarks (WebArena, SWE-bench) don't exercise spatial grounding; embodied benchmarks mix control with reasoning. ARC-AGI-3D cleanly separates them.
- **Abstract-vs-standard pairs are a measurement contribution of their own** — directly quantifying how much "planning from vague goals" an agent can do.
- **Native track is forward-compatible with VLA progress.** The planning track can be scored without a robot stack, and the same tasks become robot benchmarks once control stacks mature.

## Gotchas & tricks

- **Human baseline is from controlled studies; not a live crowdsourced number.** Compare to the 88.1% carefully.
- **High-Level ≠ "no vision."** The abstract track still needs scene understanding — the abstraction is over control, not perception.
- **Privileged-replay solvability is a lower bound on task validity, not an upper bound on robot performance.** A task being solvable by replay says nothing about whether current control stacks can execute it live.
- **Difficulty inflation.** The highest difficulty level is sparsely populated; be cautious generalizing from small-N level-4 accuracy.

## Sources

- Paper: *ARC-AGI-3D: Benchmarking Task Execution from Abstract Goals in Simulated 3D Environments* — Chen, Liang, Wang, Ma, et al. (InfRec consortium, 2026) — [arXiv:2612.28817](https://arxiv.org/abs/2612.28817).
