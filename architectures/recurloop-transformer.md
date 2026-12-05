# Recurloop Transformer

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A weight-shared transformer variant that **loops the same block twice** — vertically within a token (depth loops) and horizontally across tokens (passing each token's final state forward as recurrent memory). The paper's contribution is three ingredients that make this actually win: **gated feedback**, **asymmetric two-stream multiplexing**, and a **periodic multi-pass schedule**. Reports up to 2.39× FLOP efficiency over standard and plain-looped baselines at 113M–1.3B params.

**Prereqs:** [transformer-block](transformer-block.md), [attention](../fundamentals/attention.md)
**Related:** [mla](mla.md), [mtp](../pre-training/mtp.md)

---

## What it is

Weight-sharing proposals (Universal Transformer, looped/recurrent variants, mixers) keep reappearing because they offer a cleaner scaling knob than "add more unique layers." The historical problem: naïve weight-tied depth sharing *underperforms* equally-parameterized plain transformers.

Recurloop is a specific recipe that beats both the plain-transformer and plain-looped baselines at matched tokens and FLOPs. Its key observation: the right form of sharing is **two-axis** (depth + tokens) with a protected *unperturbed pathway*.

## How it works

Three structural pieces on top of a standard transformer block $B$:

### 1. Two-stream multiplexing

Each position carries **two residual streams**: a plain token stream $x_t^{(0)}$ and a looped stream $y_t^{(0)}$ that is repeatedly re-processed. Only the looped stream flows through the shared block each loop; the plain stream is only perturbed at merge points, preserving a *clean* channel for current-token information.

### 2. Vertical depth loops + horizontal token loops

- **Depth (vertical):** The shared block is applied $k$ times per token (standard "looped transformer" move).
- **Tokens (horizontal):** After the final depth loop at token $t$, the looped stream's *final state* is passed forward and mixed into $y_{t+1}^{(0)}$. This gives the model a recurrent carry channel without an explicit recurrent cell.

### 3. Gated feedback

The feedback between streams, and from token $t$ to token $t+1$, is passed through a learned sigmoid gate — not a plain add. Without gating, the carried signal overwhelms the clean stream and quality drops; with gating, the model learns per-position how much history to inject.

### 4. Periodic multi-pass schedule

Depth-loop count $k$ is not fixed to a single value — the schedule varies $k$ periodically across the sequence, letting cheap positions skip loops and expensive positions get more. This resembles adaptive computation but is baked into a fixed schedule, not learned per-token (which the paper reports as unstable at this scale).

## Why it matters

- **FLOP efficiency up to 2.39×** vs. standard and plain-looped baselines at 113M–1.3B. The win is at matched tokens *and* matched FLOPs — a real architectural gain, not just a parameter saving.
- **Scaled past the toy-model regime.** Prior weight-shared variants typically broke above a few hundred million params; Recurloop reports consistent gains to 1.3B.
- **Memory profile is attractive.** One shared block's parameters, reused many times, keeps the resident-weight footprint small — useful for edge inference and for throughput under memory-bandwidth pressure.
- **Orthogonal to KV-cache tricks.** Can be combined with [MLA](mla.md)-style cache compression or GQA.

## Gotchas & tricks

- **Gating is not optional.** Un-gated two-stream carry degrades to worse than a plain transformer in the paper's ablations.
- **"Asymmetric" matters.** The clean stream must be the one that is *not* re-processed; swapping the roles collapses the gain.
- **Learned adaptive depth is unstable.** The paper tried learning $k_t$ per token and it didn't beat the fixed periodic schedule — adaptive compute at this scale remains open.
- **Longer effective depth means more memory-bandwidth per output token.** The FLOP efficiency is real, but wall-clock speedup depends on whether your hardware is FLOP- or bandwidth-bound.
- **Tokenizer and positional encoding are unchanged.** Recurloop is a drop-in replacement for the transformer *block*; the rest of the stack is standard.

## Sources

- Paper: *Recurloop Transformer: Superposition Across Depth and Tokens* — Zhouchen Lin, Jiyan He et al. (PKU + ZGCI), 2026 — [arXiv:2612.03907](https://arxiv.org/abs/2612.03907).
- Background: *Universal Transformers* — Dehghani et al., 2019 — the early weight-shared depth predecessor.
- Background: *Looped Transformers* — Giannou et al., 2023 — the plain-looped baseline Recurloop beats.
