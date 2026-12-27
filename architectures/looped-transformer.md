# Looped Transformer
*Depth — a transformer with weight-tied blocks run for a variable number of iterations, enabling length-generalized algorithmic execution.*

**TL;DR:** A looped transformer reuses the **same block** for N steps, where N depends on input complexity rather than on sequence length. Recent work shows that if an LLM *writes the block's weights directly* ("looped weight-space programming"), tiny models (~20K params) can solve algorithmic tasks that same-architecture gradient-trained models fail at — and the written weights are interpretable.

**Prereqs:** [transformer-block](transformer-block.md), [attention](../fundamentals/attention.md)
**Related:** [multi-head-attention](multi-head-attention.md)

---

## What it is

A standard transformer stacks `L` distinct blocks and runs each input through all of them once. A looped transformer stacks **one** block (or a small fixed stack) and runs the input through it `N` times, with `N` chosen at inference based on problem size. The architecture is the same; the **compute budget is input-adaptive**.

Two usage modes:

1. **Learned loop** — train the block end-to-end over sampled `N` values. Classic result: can approximate iterative algorithms (BFS, sorting) under the right curriculum.
2. **Written loop** — have an LLM produce the block's weights directly, given a natural-language description of the algorithm. Call this *looped weight-space programming*.

## How it works

Block: `x_{t+1} = Block(x_t)` for `t = 0, …, N−1`, where `Block` contains attention, MLP, and (optionally) a halt-prediction head.

**Learned-loop training** curriculum: sample `N ∈ [N_min, N_max]`, mix input sizes, add supervision at each step or only at the final step. Halt predictors let the model emit "done" when the state stops changing.

**Written-loop pipeline**:

1. Describe the algorithm (e.g. "solve a maze by iterated wavefront propagation") to an LLM.
2. Have the LLM emit concrete integer or float weight matrices for the block — often by composing small primitive operators (identity attention head, routed MLP gate, …).
3. Instantiate the block and run it in a loop.

The written weights are **readable**: given weights alone, multiple other LLMs can recover a description of the algorithm.

## Why it matters

- **Length generalization**: looped transformers extend to inputs much longer than any training example, because the loop count — not the context — scales with problem size.
- **Compute at inference, not at training**: a 20K-parameter written block solves 100% of Maze-Hard; a 20K-parameter standard transformer trained on the same data solves 0%. The compute budget is in the loop, not the parameters.
- **Interpretability**: written weights offer a ground-truth target for weight-level interpretability work (SAEs, circuits). If an LLM can reverse the compilation, humans can too.
- **A third axis for reasoning**: beyond chain-of-thought (tokens as scratchpad) and tool use (external execution), this treats the block itself as a program compiled to weights.

## Gotchas & tricks

- Written-weight quality drops sharply for algorithms the LLM can't describe cleanly; selection of primitive operators matters.
- Halt prediction is delicate — most published learned-loop results use fixed `N` or an external oracle.
- Does not replace standard transformers for natural-language tasks; the win is specifically on **algorithmic** tasks with clear iterative structure.
- Cost: compiling one 20K-weight block with a frontier LLM is $1–$37 in the reported setup.

## Sources

- Paper: *Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning* — Elsayed, Heakl, Shaker, F. Khan, S. Khan, 2026 — MBZUAI — https://arxiv.org/abs/2612.41432
- Background: *Tracr* / *RASP* for human-written transformer programs — Weiss et al., 2021; Lindner et al., 2023
- Background: *Looped Transformers* — Giannou et al., 2023 — https://arxiv.org/abs/2301.13196
