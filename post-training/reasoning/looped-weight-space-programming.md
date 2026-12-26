# Looped Weight-Space Programming

*Depth — an LLM writes the weights of a small transformer block, and a looped transformer executes the algorithm by repeating that block.*

**TL;DR:** LLMs **explain** algorithms better than they **execute** them in text. This technique has the LLM produce the *weights* of a ~20K-parameter transformer block that implements one step of an algorithm, and a looped transformer repeats that block for as many iterations as the input requires. The written transformer solves **100% of Maze-Hard** (gradient descent on the same architecture solves 0%), generalizes to **100,000×100,000** mazes beyond the training distribution, and hits **100% on eight more algorithmic benchmarks** at **$1–$37 each**.

**Prereqs:** [attention](../../fundamentals/attention.md), [transformer-block](../../architectures/transformer-block.md)
**Related:** [long-cot-rl](long-cot-rl.md), [README](README.md)

---

## What it is

A three-step pipeline that turns long-horizon algorithmic reasoning into weight-space synthesis:

1. **Describe the step.** An LLM reads an algorithm specification (pseudocode or high-level description) and produces the weights of a small transformer block that implements one iteration of that algorithm.
2. **Loop the block.** A looped transformer runs the same block repeatedly on the input, producing the next partial state each time.
3. **Terminate.** Loop termination is driven by the input or the algorithm's halting condition — not by learned CoT tokens.

The LLM writes tensors, not text. Inference is a fixed-size looped transformer carrying out the algorithm whose shape the LLM decided.

---

## How it works

### Why weight-writing is tractable

Algorithmic steps for the benchmarks tested (shortest-path step, BFS expansion, graph coloring step, sorting pass) are **small, regular, and composable**. A transformer block of ~20K parameters is enough to implement one such step when its weights are deliberately chosen. Gradient descent, by contrast, struggles to discover such solutions from scratch at that size — the loss landscape doesn't guide the optimizer to the sparse "algorithm" weights.

### The loop

Shared-weight iteration — one block, applied $k$ times:

```
x_0 = embed(input)
for i in 1..k:
    x_i = Block(x_{i-1})
output = unembed(x_k)
```

$k$ is chosen by the problem (e.g., $k \ge $ grid diameter for maze solving). In this sense the model's "thinking depth" is set at inference time, not in the weights.

### Headline numbers

- **Maze-Hard:** written transformer solves 100%; gradient-descent-trained transformer at the same size solves 0%.
- **Out-of-distribution scaling:** the same written weights generalize to a **100,000 × 100,000 maze** — far outside training distribution. This is the key depth-scaling signal.
- **Eight more algorithmic benchmarks:** 100% accuracy on all; **$1–$37 per benchmark** total (LLM cost to write the weights).

## Why it matters

- **A non-RL path for algorithmic reasoning.** CoT RL spends tokens and compute to approximate algorithms; this spends weights and inference loops to execute them exactly.
- **Depth generalization.** Looped transformers run as many iterations as the input demands, so correctness extends to inputs much larger than any example the LLM saw while writing the block.
- **New primitive for hybrid stacks.** A big LLM for reasoning + a tiny written transformer for the step inside a loop is a different division of labor than "LLM calls a tool" or "LLM writes Python."

## Gotchas & tricks

- **Only works where the algorithm is a transformer-sized step.** Algorithms with wide branching per step or non-trivial state don't fit in 20K parameters. The benchmarks are chosen to fit.
- **Verification is non-trivial.** How do you know the LLM-written weights implement the spec rather than overfitting the training-distribution examples? The OOD generalization (100k × 100k maze) is the strongest evidence, but a formal check is not part of the pipeline.
- **Cost scales with algorithm complexity, not with input size.** The $1–$37 per benchmark is the cost of *writing* the block once; running it at scale is near-free (a tiny model in a loop).
- **Looping depth matters.** Under-iterated ($k$ too small) loses correctness; over-iterated wastes compute. Needs a per-problem heuristic.
- **Not CoT — not inspectable.** The looped intermediate activations are not language; you can't read them to debug. Debugging happens at the weight-write stage, in the LLM's text output.

## Sources

- Paper: *Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning* — Elsayed, Heakl, Shaker, Khan, Khan, MBZUAI, 2026, [arXiv 2612.41432](https://arxiv.org/abs/2612.41432).
- Related: *Looped Transformers as Programmable Computers* — Giannou et al., 2023 — earlier theoretical result that looped transformers are Turing-complete, paving the way for weight-space programming.
