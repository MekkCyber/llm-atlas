# Agent Harnesses

*Taxonomy — the design space of what sits between the model and the environment in an agent system.*

**TL;DR:** An agent harness is the program that exposes tools, holds memory, enforces output shapes, and routes sub-tasks. Designs vary along two axes: **how much structure is baked in** (minimal primitives vs. heavily scaffolded flows) and **how domain-specific** the scaffolding is. The modern default for frontier models is a minimal harness with a shell, memory, and a cost meter; scaffolded and vendor-specific harnesses still win on weaker base models and for narrow deployment targets.

**Related taxonomies:** (none yet)
**Depth files covered here:** [minimal-harness](minimal-harness.md) · [context-self-management](context-self-management.md)

---

## The problem

A raw LLM cannot act. Something has to turn tokens into tool calls, remember what happened, decide when to stop, and surface a cost signal. That something is the harness. Where to draw the line between "harness decides" and "model decides" is the central design question.

## The shared pattern

Every harness exposes some subset of: **tools** (callable actions), **memory** (what the model can read across steps), **control flow** (planner / sub-agent routing), **schema enforcement** (structured outputs), and **budget / stop conditions**. Designs differ in which of these are explicit code and which are left to the model.

## Variants

| Technique | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| [minimal-harness](minimal-harness.md) | Shell + scratch memory + cost meter; model decides the rest | Needs a strong model to self-structure | Frontier models; tasks where the right structure isn't known ahead of time |
| Scaffolded planner+executor | Planner LLM decomposes; executor LLM(s) run steps | Extra LLM calls per step; planner can mis-decompose | Weak/mid models; pipelines with a known decomposition |
| Vendor first-party harness | Tool schemas + retrieval + guardrails tuned to one vendor model | Portability is poor; often sub-optimal on competing models | Deploying that vendor's model "as intended" |
| [context-self-management](context-self-management.md) | Editable context graph with fold/unfold summaries | Model must learn to maintain the graph | Long-horizon tasks where context overflow dominates failure |
| RL-co-designed harness | Harness held fixed during the agent's RL training | Deploy-time harness must match the train-time one | Agents RL-trained on specific environments |

## How to choose

- **Frontier model, open-ended task?** Start with minimal. Benchmark against a "do nothing" baseline before adding features.
- **Weak model or narrow task?** Scaffolded planner+executor. The planner carries the burden the model can't.
- **Long-horizon agent (hours of work, deep tool trees)?** Add explicit context self-management on top of a minimal harness.
- **You're RL-training the agent?** The harness is part of the training environment. Don't swap it at deploy time.

Harness features that always earn their place: a **cost meter** (lets the model self-ration), **sandboxed shell** (security), and **deterministic replay** (so a failed run can be debugged without re-paying for rollouts).

## Adjacent but distinct

- **Agent RL recipes** ([agent-rl-environment-generation.md](agent-rl-environment-generation.md)) — about training the model, not the harness shape.
- **Prompt engineering** — about the text you put in; harness is about the program around it.
- **Multi-agent orchestration frameworks** — one specific harness family (scaffolded planner+executor with many executors).

## Sources

- Paper: *Freehand: The Bitter Lesson Comes to Agent Harnesses* — Zeng et al., 2026, arXiv 2612.02442 — minimal-harness position and empirics.
- Paper: *Self-Context: Graph-Based Context Self-Management for Long-Horizon Agents* — Wang et al., 2026, arXiv 2612.01681.
