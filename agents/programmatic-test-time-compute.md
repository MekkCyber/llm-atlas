# Programmatic test-time compute
*Depth — spend test-time compute on an agent that writes and runs a per-sample program over a library of specialist tools.*

**TL;DR:** Instead of designing a fixed pipeline, hand each input to an off-the-shelf **coding agent**. The agent writes a short program that calls existing task-specific methods as tools, runs it, and returns the result. No task-specific training. In the first paper to position this as a general recipe (*Agentic Geometric Perception*, NVIDIA 2026), the approach beats the strongest fixed method in **15 of 16 benchmark settings across 12 tasks**, with gains up to **5.8×**. The generated programs themselves are a useful artefact — they expose which combinations of methods actually work.

**Prereqs:** *(none)*
**Related:** [mcts](../post-training/reasoning/mcts.md), [long-cot-rl](../post-training/reasoning/long-cot-rl.md)

---

## What it is

A shape for test-time compute: **program synthesis over a tool graph**. The agent receives the task and a tool library (`library = {method_a, method_b, ...}`), and emits:

```python
def solve(x):
    y1 = method_a(x)
    y2 = method_b(x, y1)
    if agreement(y1, y2) > tau:
        return y1
    return method_c(x, y2)
```

The program runs; the result is returned. The agent is not trained on the task — it is the same general-purpose coding agent used for arbitrary software tasks.

## How it works

Three ingredients:

- **Tool library.** The existing specialist methods for the domain — pose estimators, trackers, retrievers, verifiers. These are the primitives.
- **Coding agent.** An LLM that has been tuned for code generation and shell-style tool use. It sees the task spec and the library's interface, and writes a program per sample.
- **Execution harness.** Runs the program with timeouts and surfaces errors back to the agent so it can self-correct.

The agent is *not* trained on the task. All adaptation happens inside the generated program.

## Why it matters

- Reframes test-time compute: not "more reasoning tokens inside one forward pass" but *orchestration over a tool graph*. The agent explores which combinations of methods work for this sample.
- Zero task-specific training means the recipe transfers to any domain where a library of specialist methods exists — retrieval, search, perception, verification.
- The program is interpretable in a way a long chain-of-thought is not: the sequence of tool calls is a human-readable trace of the inference.

## Gotchas & tricks

- Tool-library size matters: too few and the agent has nothing to compose; too many and the program-synthesis search space explodes.
- Latency is dominated by program execution, not the agent's writing step, so profile the tool library before worrying about the agent model size.
- The agent needs to see tool *interfaces* (signatures, expected inputs/outputs), not the tool internals — treat tools as opaque callables with well-documented contracts.
- Pair with a verifier or self-check so the agent can detect its own failures and rewrite the program; without this the wins come mostly from the few samples where the agent happens to pick the right combination on the first try.

## Sources

- Paper: *Agentic Geometric Perception* — Song, Badki, Su et al., NVIDIA — arXiv 2612.06322. First large-scale demonstration of the recipe across 12 geometric-perception tasks with up to 5.8× gain.
