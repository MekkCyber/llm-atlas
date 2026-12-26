# RSIBench

*Depth — a benchmark that scores whether an agent can improve its own harness when the model's weights are frozen.*

**TL;DR:** RSIBench isolates one axis of recursive self-improvement: harness quality. The agent is given a shared open-source Pi harness (prompts, tools, memory, orchestration) and asked to patch it; the patched harness is then evaluated on **held-out tasks** so the gain can't come from memorizing train tasks. Across 100 tasks in 4 domains, **Claude Opus 5 gains +8.33 points** over the base harness, while **GPT-5.5's gain is small and uneven** — concrete evidence that harness-editing is a distinct capability from task solving.

**Prereqs:** [agents/README.md](README.md), [evaluation/README.md](../evaluation/README.md)
**Related:** [_recursive-self-improvement](_recursive-self-improvement.md)

---

## What it is

A benchmark, not a method. The scoring protocol:

1. Start from a shared Pi harness (open-source baseline).
2. Give the agent write access to the harness's Python files and read access to a *train* set of tasks.
3. Let it propose and validate patches to the harness over some budget.
4. Freeze the final harness and score it on a *test* set of tasks that was never visible during patching.

Model weights never change. The benchmark attributes test-set gains to the harness patches themselves.

---

## How it works

### Task coverage

- **100 tasks**, split across **4 domains**.
- Each domain contributes a mix of easy / medium / hard tasks, with explicit train/test partitioning.

### What the agent can touch

The Pi harness exposes editable slots for:

- System prompts and tool descriptions.
- Tool wrappers (how tool outputs are parsed/retried).
- Memory and context-compaction logic.
- Orchestration flow (planner → executor → critic loops).

Weights are held fixed; the evaluation model is the same before and after.

### Scoring

The reported metric is the **held-out task pass rate** of the agent running under the final (patched) harness, minus the pass rate of the same model under the baseline harness.

## Why it matters

- **Separates two capabilities that the field conflates.** "Self-improvement" results often mix solving harder tasks with editing one's own code; RSIBench pins the second axis down.
- **Harness quality is already load-bearing.** 8 points on a 100-task mix from scaffolding edits alone is substantial — plausibly more than many weight-level interventions deliver.
- **Clean gate for frontier model claims.** If a model doesn't improve on RSIBench, claims that it can bootstrap itself via scaffolding edits are suspect.

## Gotchas & tricks

- **Train/test leakage is the first failure mode.** The benchmark's integrity depends on test tasks being invisible during patching. Running the model on test tasks during harness debugging — even accidentally — invalidates the gain.
- **Budget matters.** RSI gains compound with patch budget; two systems differing only in wall-clock budget can swap places.
- **Gain is model-specific.** The 8.33-point Opus 5 result does not generalize; GPT-5.5 shows that the same Pi starting harness does not necessarily unlock improvement in every model.
- **Pi harness is not neutral.** The patches are relative to a specific baseline; the gap would shrink against a more polished baseline. Treat scores as "can this model improve *this* harness," not "how good is this model's harness in absolute terms."

## Sources

- Paper: *RSIBench: Can AI Agents Improve Their Own Harnesses?* — Zhang et al., 2026, [arXiv 2612.41450](https://arxiv.org/abs/2612.41450).
