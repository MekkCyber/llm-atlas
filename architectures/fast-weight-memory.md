# Fast-Weight External Memory
*Depth — an external memory module programmed via fast weights, giving a fixed-window LM constant-memory recall over long histories.*

**TL;DR:** Give a pretrained, fixed-attention-window LM a small external neural memory whose weights are *programmed* on-the-fly from the input (fast-weight programming) rather than *trained* with gradient descent. The base model stays frozen; the memory's fast-weight slots carry per-conversation knowledge. Because the memory is a fixed-size tensor, inference remains constant-memory regardless of how long the history grows.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md), [README.md](README.md)
**Related:** [../inference/README.md](../inference/README.md), [multi-head-attention.md](multi-head-attention.md), [mla.md](mla.md)

---

## What it is

A parameter block that lives alongside the frozen base LM and acts as its long-term memory. Classic "fast weights" are weights updated by a learned rule from activations, in contrast to "slow weights" updated by backprop during training. Here the fast weights encode whatever has scrolled out of the attention window, so the base model can still retrieve it later.

The approach sits between three familiar neighbours:

- **KV-cache / long-context attention** — unbounded in the worst case; quadratic cost.
- **Retrieval (RAG)** — depends on an external index and embeddings.
- **Fast-weight memory** — bounded-size internal memory, no index, no gradient updates at serving.

## How it works

- A small set of key / value slots (`K_fast, V_fast`) is attached to the frozen model.
- A learned *update rule* reads the current hidden state and, optionally, the attention window, and produces a delta to apply to `K_fast, V_fast` (outer-product update or a learned MLP).
- A learned *readout* lets the model attend to `(K_fast, V_fast)` alongside its normal KV cache during a forward pass.
- Only the update rule, readout, and any lightweight adapters are trained; the base model weights are frozen.
- At inference, each new token updates the fast weights in O(1) and the model attends to a constant-size memory.

## Why it matters

Positions fast-weight memory as a serious long-context option without:

- **Quadratic attention cost** (unlike plain long-context),
- **External index + chunking** (unlike RAG),
- **Serving-time gradient updates** (unlike test-time training).

On long-context benchmarks, a fixed-window model can recall information that has long left its attention window. Compatible with KV-cache eviction and SSM-style approaches rather than competing with them.

## Gotchas & tricks

- Fast-weight capacity is fixed — there is a limit on how much history it can faithfully preserve. Evaluate at your target horizon, not a toy one.
- The update rule interacts with the base model's position encoding; naively adding memory can break RoPE-style assumptions about where in the sequence tokens live.
- Memory is not addressable by content the way RAG is — expect degradation on tasks that need pinpoint retrieval from a huge corpus.
- No gradient updates at serving means the memory cannot *learn new skills* — only remember new facts the readout can access.
- Compose with KV-cache eviction: fast weights hold the summary, KV cache holds the recent window.

## Sources

- Paper: *Fast Weight External Memory* — Yuan, Wang, Benti, 2026 — [arXiv:2612.27029](https://arxiv.org/abs/2612.27029)
- Historical fast-weight programming literature (Schmidhuber et al.) is the intellectual ancestor.
