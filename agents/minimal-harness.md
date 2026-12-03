# Minimal Agent Harness
*Depth — the "shell + memory + meter" harness pattern, and the empirical case that it beats scaffolded harnesses on frontier models.*

**TL;DR:** A minimal harness exposes only three primitives to the model: a **shell** (run arbitrary commands), a **scratch memory** (notes the model writes and reads itself), and a **cost meter** (tokens / dollars / wall-clock). No pre-planned sub-agents, no forced JSON schemas, no retrieval glue. On frontier models across multiple domains, this beats vendor-specific first-party harnesses in both task quality and cost. The pattern inverts on weaker models, which still benefit from scaffolding.

**Prereqs:** [README.md](./README.md)
**Related:** [research-ideation.md](./research-ideation.md) · [agent-rl-environment-generation.md](./agent-rl-environment-generation.md) · [context-self-management.md](./context-self-management.md)

---

## What it is

An **agent harness** is the surrounding program that turns a language model into an agent: tools, memory, retry logic, sub-agent routing, output parsers, everything between the model and the environment. "Minimal" means the harness stops at the irreducible primitives and lets the model do everything else in-context.

The three primitives:
- **Shell** — one tool: run an arbitrary command, get stdout/stderr.
- **Memory** — a scratch file (or key-value map) the model reads and writes freely.
- **Meter** — the model can query its remaining token/cost budget.

Everything else — planning, retrieval, sub-task dispatch, format enforcement — is emergent model behavior, not harness code.

## How it works

On each step, the model sees the task, the memory, the meter, and the shell's last output. It emits either a shell command, a memory edit, or a final answer. No tool-specific schemas; the shell is the universal interface.

The harness itself is a few hundred lines of code. Compare to a scaffolded harness, which typically has:
- a planner LLM call,
- a per-tool argument-schema check,
- a retrieval index over past outputs,
- a sub-agent dispatcher,
- output parsers for each tool.

On a frontier model, every one of those layers is something the model *could have done inline* and does it slightly better with context than the harness does without context.

## Why it matters

- **Harness complexity is a pre-scaling artifact.** Scaffolded harnesses were built against weaker models that needed help. On frontier models the help is counterproductive: the harness constrains behaviors the model can discover itself.
- **"The best harness is the one that decides the least."** The paper's framing. Benchmark a candidate harness against a do-nothing baseline before adding scaffolding.
- **Operationally cheaper.** No planner LLM call per step, no sub-agent chain. Fewer tokens per task at higher quality.
- **Cost meter is load-bearing.** The model's ability to self-ration depends on seeing its own budget. Without the meter it either overshoots (infinite scroll) or quits early.

## Gotchas & tricks

- **Still fails on weaker models.** The "less structure wins" claim is specific to frontier models. If your base model is a 7–30B open model, scaffolding often helps.
- **Shell as the universal interface has a security surface.** In production, sandbox it; the paper's experiments run inside containers or VMs.
- **Memory grows unboundedly.** Without a summary primitive, memory becomes the next scaling bottleneck — see [context-self-management.md](./context-self-management.md) for an editable-graph alternative.
- **Doesn't say anything about *training* agents.** Minimal harness is an inference-time design. Agents that are RL-trained for a specific harness (see [agent-rl-environment-generation.md](./agent-rl-environment-generation.md)) need matching harnesses at deploy time.
- **Ablate before adding.** A new harness feature should beat the no-feature baseline on the actual benchmark. Most don't.

## Sources

- Paper: *Freehand: The Bitter Lesson Comes to Agent Harnesses* — Zeng et al., Microsoft Research, 2026, arXiv 2612.02442.
- Related: [_agent-harnesses.md](./_agent-harnesses.md) — taxonomy of harness designs.
