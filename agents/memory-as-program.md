# Memory as Program (MemAP)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** An agent memory framework where past experience is compiled into *executable programs* instead of stored as text snippets. Each program queries memory through a symbolic interface, estimates action values from past returns, enforces admissibility constraints, and updates state from feedback. The main LLM retains veto power — the programs are advisory. MemAP reaches 61.9% on WebArena with GPT-4o and 68.7% with GPT-5.

**Prereqs:** [README.md](README.md), [../post-training/reasoning/mcts.md](../post-training/reasoning/mcts.md)
**Related:** [memory-writer.md](memory-writer.md)

---

## What it is

A long-term agent memory alternative to "store a text summary and reread it." Each piece of experience becomes a small program — a Python-like control policy that takes the current state and returns an action recommendation plus an admissibility check. At inference the agent *runs* relevant programs on the current state instead of prompting the LLM with raw history. The LLM stays in the loop as the final decider: program outputs are advisory, not binding.

---

## How it works

1. **Compile.** When an episode ends, condense its trajectory into a program with (a) a symbolic state abstraction, (b) a value estimate derived from the episode's return, and (c) an admissibility predicate (when this program is relevant).
2. **Index.** Store programs by state-abstraction signature rather than by text similarity. Retrieval looks up programs whose admissibility matches the current state.
3. **Execute.** For each decision step, retrieve candidate programs, run each on the current state to get (action recommendation, estimated value, admissibility OK). Aggregate across programs and pass the summary back to the LLM as a tool-style observation.
4. **Veto.** The LLM reads the recommendations as advice; it still issues the final action. If the LLM overrides and the override succeeds, that episode compiles into a new program.
5. **Update.** Programs maintain per-invocation success counts; stale or counter-productive programs are retired.

---

## Why it matters

Text memory in agents has two chronic problems: retrieval degrades as the store grows (more noise competing with signal) and reasoning over retrieved snippets is expensive. Program-shaped memory:

- **Scales better with memory size** — admissibility predicates filter precisely rather than by string similarity.
- **Is inspectable** — you can read what the agent "learned" as code, not as a soup of reflections.
- **Is composable** — programs can call programs; patterns can be lifted into libraries.

This moves agent memory closer to how humans use procedural knowledge: internalized routines that get run, not texts that get reread.

## Gotchas & tricks

- **Program synthesis quality** is the critical path. A bad compile step yields a lot of unreliable programs. In practice, use the agent's strongest reasoner (not a cheap model) for compilation.
- **Admissibility false negatives** silently hide relevant experience. Prefer over-triggering (more candidate programs, aggregated down) over strict filters.
- **Value estimates** from single episodes are noisy. Blend per-program value with a trust-weighted prior until the program has been triggered enough times.

## Sources

- Paper: *Memory as Program: Should Agents Run Their Experience Instead of Rereading It?* — Tang, Li, Shao, Yin, 2026 — [arXiv:2612.38570](https://arxiv.org/abs/2612.38570).
