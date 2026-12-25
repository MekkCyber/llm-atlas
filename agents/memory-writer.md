# Dedicated Memory Writer
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A long-term memory system where a *separate* model is trained whose only job is to extract structured items from the agent's interaction history and write them to memory. Training is two-stage: SFT on seed traces, then RL with a downstream-task-utility reward. Two Pareto points are released as variants — a Quality Writer and an Efficient Writer — making the quality-vs-write-length tradeoff explicit instead of an afterthought.

**Prereqs:** [../post-training/grpo.md](../post-training/grpo.md), [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md)
**Related:** [memory-as-program.md](memory-as-program.md), [README.md](README.md)

---

## What it is

Most agent memory systems have the main agent decide what to remember as a side effect of its own reasoning. A dedicated memory writer splits that responsibility off: the writer is a smaller fine-tuned model that sees an interaction window and emits a structured write (facts, events, task progress, user preferences) into long-term store. The main agent reads from that store later through a retriever.

The point is that writing memory is a *skill* with its own quality-vs-efficiency curve, and treating it as such lets you optimize each half of the RAG-for-agents loop independently — the way retrievers and readers are now trained separately.

---

## How it works

The MemoraX recipe (Qwen3.5-9B base) trains the writer in two stages:

1. **Stage 1 — SFT** on seed writer traces: pairs of (interaction window → desired memory writes), collected from stronger agents and filtered.
2. **Stage 2 — RL** with a reward from downstream task utility: does the memory, when later retrieved and conditioned on, lead the agent to succeed? GRPO-style group-relative advantages are used.

Two variants are trained with different reward weights on write length:

- **Quality Writer** — maximizes downstream recall at any token cost. Writes are long and detailed.
- **Efficient Writer** — adds a strong length penalty; writes are short and compressed.

Both run as drop-in writers in front of any standard retrieval-based memory store.

---

## Why it matters

The retrieval side of RAG-for-agents has been studied heavily; the *writing* side has been "whatever the LLM happens to summarize." Framing writing as a trainable skill with an explicit Pareto surface:

- lets long-horizon agents pay only for memory quality they need,
- gives a clean target for scaling laws (writer size vs. downstream recall), and
- separates the writer from the reasoner so a weaker reasoner can still benefit from a strong writer (and vice-versa).

## Gotchas & tricks

- **Reward sparsity.** Downstream-utility rewards fire only on task completion. Shaping with proxy rewards (write recall against a gold summary) at the SFT stage helps.
- **Write format.** Structured writes (JSON entries with typed fields) are easier to retrieve against than free text — the writer should emit the schema the retriever was trained on.
- **Hallucinated writes.** A writer trained only for recall can invent plausible-sounding facts. Pair with a verifier or constrain writes to extracted spans.
- **Context window.** The writer's input window has to cover enough interaction history to catch events; overlap chunks rather than hard-cutting.

## Sources

- Paper: *Learning What to Remember: Dedicated Memory Writers for Long-Term AI Agents* — You et al., 2026 — [arXiv:2612.37536](https://arxiv.org/abs/2612.37536).
