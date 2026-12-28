# Looped Transformer (Weight-Space Programming)
*Depth — a weight-tied transformer block iterated as an unrolled loop, with weights optionally *written* by an LLM rather than trained.*

**TL;DR:** A looped transformer runs the *same* transformer block $K$ times with shared parameters: one forward pass = $K$ loop iterations. The architecture lets a single small block implement an algorithm one step per loop. *Looped Weight-Space Programming* (MBZUAI, 2026) goes further: an LLM *writes the weights* of the block so one iteration implements one step of a target algorithm. On Maze-Hard, a 20K-param written looped transformer solves 100% of mazes while the same architecture trained by SGD solves 0%.

**Prereqs:** [transformer-block](transformer-block.md), [multi-head-attention](multi-head-attention.md)
**Related:** [../interpretability/README.md](../interpretability/README.md), [../post-training/reasoning/mcts.md](../post-training/reasoning/mcts.md)

---

## What it is

A **looped transformer** is a transformer block applied $K$ times with the *same* weights:

$$
h_0 = \text{embed}(x) \qquad h_{k+1} = \text{Block}(h_k) \qquad \text{out} = \text{unembed}(h_K)
$$

Parameter count is independent of $K$ — one block's worth. The loop depth can be dynamic (halt when a token predicts "done") or fixed.

**Weight-space programming** asks an LLM to *output the parameters* of such a block so that one iteration implements one step of a specified algorithm. The LLM is the programmer; the looped block is the runtime; executing the algorithm is a forward pass. No gradient descent trains the block.

## How it works

### The looped block

A standard transformer block (attention + FFN + residual, with pre/post-norm) can encode:

- **Pointer following** via attention — queries select positions whose keys match.
- **Conditional branching** via gating in the FFN.
- **State update** via the residual stream.

Chaining the block $K$ times unrolls $K$ steps of an algorithm defined by its pointer / branch / update behaviors. Because the block is weight-tied, writing its parameters once defines every step.

### LLM-written weights

The LLM is given: (1) the target algorithm, (2) the block's tensor shapes, (3) a small standard library of hand-crafted "neural primitives" (one-hot projections, soft comparisons, additive gates). It emits weight tensors directly. The authors report the model can do this for a range of long-horizon algorithmic tasks (maze solving, path tracing, graph reachability, parity, arithmetic).

The written network is tiny — ~20K parameters for Maze-Hard. The small size is the point: one algorithmic step is simple, even if iterating it for many loops is powerful.

### Comparison to trained looped transformers

Gradient descent on the same architecture and the same task set converges to local optima that fail the hard regime. Written weights land on a *sharp*, interpretable minimum that generalizes perfectly. On Maze-Hard: SGD 0% → written 100%.

## Why it matters

- **A sharp counterexample to "learning > programming."** For some task shapes (long-horizon, discrete, exact) optimization fails where symbolic construction succeeds. Points at a gap in current training.
- **Known-solution networks for interp and opt research.** Written networks have an exact algorithmic interpretation. They're valuable testbeds for mechanistic-interpretability tools (does your SAE recover the algorithm?) and optimization research (why can't SGD reach this?).
- **A new output channel for LLMs.** Code-generation lets LLMs produce symbolic programs. Weight-space programming lets them produce *neural modules*. Potentially useful for agent toolchains that assemble neural components on the fly.

## Gotchas & tricks

- **The primitives library is doing real work.** Written weights aren't invented from scratch — they compose a small set of hand-crafted motifs. The LLM's job is more like "pick-and-wire" than "design from scratch." This limits what tasks are expressible.
- **Loop count must match problem depth.** If $K$ is smaller than the algorithm's steps, the forward pass truncates and the answer is wrong. Dynamic halting (predict "done" at each step) helps but doesn't fully eliminate this.
- **Gradient descent *can* find similar solutions sometimes.** The 0% vs 100% gap on Maze-Hard is architecture + dataset specific; on easier tasks SGD does fine. The written-vs-trained comparison matters most as a demonstration that it's *possible*, not as a claim SGD universally fails.
- **Fragile to tokenization / embedding changes.** The written weights assume a specific embedding of the task into token / position space. Reusing a written block requires matching that embedding exactly.
- **Not a substitute for learned representations.** For tasks without a clean step-by-step algorithm (natural language, perception), writing doesn't apply.

## Sources

- Paper: *Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning* — Elsayed, Heakl, Shaker, F. Khan, S. Khan, MBZUAI, 2026 — [arXiv 2612.41432](https://arxiv.org/abs/2612.41432).
- Background: *Looped Transformers as Programmable Computers* — Giannou et al., 2023 — the looped-transformer-as-RASP-executor theory.
- Background: *Universal Transformers* — Dehghani et al., 2018 — recurrent / weight-tied depth.
