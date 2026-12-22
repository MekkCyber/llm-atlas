# Agent Harness
*Depth — the software that routes tokens, tools, and state between the LLM and the host.*

**TL;DR:** An agent harness is the stateful control plane that sits between an LLM and the outside world: it stitches prompts, mediates tool calls, manages plugin lifecycles, and persists what the model has seen. It is not the model and not the environment; it is the piece that makes "LLM + tools" behave like one program. A buggy harness silently corrupts prompts, runs the wrong tool, or leaks state across turns — none of which show up as model errors. Recent work (vHarness, 2026) argues the harness is now a correctness surface worth treating like an OS kernel.

**Prereqs:** [README](README.md)
**Related:** [../safety/cot-monitoring.md](../safety/cot-monitoring.md), [../safety/safety-case.md](../safety/safety-case.md), [../systems/README.md](../systems/README.md)

---

## What it is

A concrete harness has to answer at least these:

- **Prompt assembly.** Which system prompt, chat history, tool schemas and retrieved context the model sees at each turn, in which order.
- **Tool mediation.** Which tool calls are permitted, how arguments are validated, how results come back into the context.
- **Plugin lifecycle.** How long-running plugins (browsers, shells, filesystems) are started, torn down, and restored across sessions.
- **State persistence.** What survives across turns: tool state, memory, session scratchpads, caches.

Pi (Claude Code–adjacent) and DeepSeek Harness (DSH) are current open examples. Cursor, Devin, and every production agent stack ship one, usually not isolated as a crisply named component.

## How it works

A useful correctness frame from vHarness is **async safety**, three properties that a harness should preserve:

- **Causal prompt integrity** — the context delivered to turn $t$ is a faithful transcript of everything the harness committed to before turn $t$. No silent reordering, no dropped messages, no stale snapshots.
- **Mediated tool execution** — every tool call that affects the world goes through the harness's permission and sandbox logic. There is no out-of-band path from the model to a side effect.
- **Quiescent plugin lifecycles** — a plugin either services the current request or is cleanly stopped; it does not partially-execute across concurrent turns.

The microkernel pattern (vHarness) splits the harness into:

- A small **stateful core** (prompt stitching, dispatch, lifecycle) kept in a verified language (Rust + Verus in vHarness).
- Large **stateless or quiescent services** (I/O, formatters, model-specific adapters) left in ordinary code.

Only the core is formally verified; the services are tested the usual way. The claim is that most of the "silent corruption" bugs come from the core, so a small verified core captures most of the value.

## Why it matters

- **A correctness surface model-level safety can't fix.** Prompt-integrity bugs survive CoT monitoring, refusal training and output classifiers — the model never sees the mistake.
- **Historical bug rate is not small.** vHarness reports ~846 historical stateful bugs across Pi and DSH; their verified kernel would have prevented ~52% of them. Agent harnesses are not yet mature software.
- **Harnesses are getting more complex, not less.** Long-running browsers, computer use, multi-plugin sessions, cross-session memory all expand the harness's state space.

## Gotchas & tricks

- **Race conditions between turns look like model mistakes.** If plugin state from turn $t-1$ leaks into turn $t$, the model's next action is wrong-but-coherent — easy to misattribute to the model.
- **"Prompt engineering" fixes mask harness bugs.** If injecting more context makes a problem go away, check whether the earlier context was being delivered correctly before concluding the model needs more instructions.
- **Format-only changes can be structural.** Reordering tool-result blocks or truncating one deterministically changes the model's behavior; the harness is where that policy lives.
- **Eval harnesses and production harnesses diverge.** Benchmarks often use thin harnesses with no plugin lifecycle; production models face a thicker one with different bug surfaces.

## Sources

- Paper: *Formally Verifying AI Agent Harnesses via a Microkernel Architecture (vHarness)* — Zhang et al., SJTU IPADS & Huawei, 2026 — [arXiv:2612.20556](https://arxiv.org/abs/2612.20556). Defines async safety, microkernel split, and reports 52% historical-bug coverage with ~1 ms per-turn overhead.
