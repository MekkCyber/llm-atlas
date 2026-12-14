# Agent Harness Evolution
*Depth — self-modifying agent scaffolding as a test-time improvement loop.*

**TL;DR:** An agent's **harness** is the code around the LLM — the tool definitions, the control loop, the context-management policies, the prompt scaffolding. Harness evolution treats this code as an **evolvable artifact**: the agent proposes edits to its own harness, scores variants on a held-out task split, and keeps the winners. Model weights never move. For search agents in particular, this yields larger gains than weight-based RL, more cheaply.

**Prereqs:** [tool-calling](../agents/README.md)
**Related:** [recursive-self-play](../post-training/recursive-self-play.md)

---

## What it is

A test-time improvement method that targets the *scaffold*, not the model. The scaffold's code (tool definitions, control logic, prompt templates) is extracted into a mutable program; the agent generates candidate edits; a scoring run evaluates each candidate; the best replaces the current harness.

Harness vs. weights trade-off:

| Axis | Weight-based RL | Harness evolution |
| --- | --- | --- |
| What changes | Model parameters | Scaffolding code |
| Compute | Hundreds of GPU-hours | Thousands of LLM inference calls |
| Reversibility | Hard | Trivial (keep a git log) |
| Transferability | Locked to the model | Portable across models |
| Ceiling | Bound by task + model | Bound by the scaffolding language |

## How it works

A typical loop (e.g. **SearchEvo**):

1. **Initialize** a harness: a baseline tool set + control flow. Score it on a *practice* task split.
2. **Propose mutations.** The agent inspects failing trajectories and suggests edits — a new tool, a rewritten control branch, a revised prompt.
3. **Apply and evaluate.** Run the mutated harness on the practice split. Keep it if the aggregate score improves beyond a noise band.
4. **Recurse.** Treat the new harness as the base and repeat. Early stop when K consecutive proposals fail to improve.
5. **Transfer.** Evaluate the evolved harness on a held-out benchmark it never trained on.

The agent's role is both *programmer* (writing the mutations) and *evaluator* (deciding which trajectories to regress on). The practice split acts as the fitness function.

## Why it matters

For many agentic benchmarks, the gap between a vanilla ReAct loop and a hand-tuned harness is larger than the gap between two strong LLMs with the same harness. Automating the hand-tuning step lets a frozen frontier model catch up on agent benchmarks without any training cost — and the improved scaffolding transfers to adjacent tasks.

More broadly, this is a concrete instance of *recursive self-improvement without weight updates*: a system that gets better at a task by rewriting its own surrounding infrastructure, bounded by the expressivity of the scaffolding language rather than by data.

## Gotchas & tricks

- **Over-fitting to the practice split.** If the practice and test distributions drift apart, evolved harnesses regress. Hold out a validation split for early stopping, separate from the practice split used for scoring.
- **Monotonicity isn't guaranteed.** A mutation can regress aggregate score while winning specific hard cases. Keep a population, not a single best.
- **Cost accounting.** Each candidate needs a full practice-split evaluation. Aggressive pruning (score on a small sample first, then full sweep) is essential.
- **Tool proliferation.** Agents tend to invent many niche tools. Add a size/complexity penalty, or the harness bloats to the point of reasoning errors.
- **Infinite loops.** A proposed control flow can introduce non-terminating paths. Always wrap evaluation runs in a timeout.

## Sources

- Paper: *Rethinking Search Agents Beyond Weights: Harness Evolution via Recursive Self-Improvement* — Li et al., KlingAI, 2026 — arXiv:2612.15230.
- Prior art: ADAS (Automated Design of Agentic Systems), 2024.
- Prior art: GPT-Swarm, Programming language of thoughts, Voyager — iterative skill-library construction.
