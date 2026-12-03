# Context Self-Management
*Depth — expose context as an editable working graph with fold/unfold summaries that the LLM itself maintains, as in Self-Context.*

**TL;DR:** Long-horizon agents collapse less from reasoning limits than from context-management failures (forgotten goals, duplicated subgoals, lost intermediate state). Context self-management makes memory a *first-class, LLM-visible* object: a working graph the model edits, with the ability to **fold** a subtree into a summary and later **unfold** the summary back to full detail when it needs the specifics. Reported gains on three long-horizon benchmarks come from better task success *and* fewer tokens per step, with no base-model retraining.

**Prereqs:** [README.md](./README.md), [minimal-harness.md](./minimal-harness.md)
**Related:** [../post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md) · [_agent-harnesses.md](./_agent-harnesses.md)

---

## What it is

A plug-in layer between the LLM and its native agent harness. The LLM sees, at each step:

- A **working graph** of nodes: goals, intermediate results, open questions, notes. Nodes have parents/children; the LLM can add, edit, link, and delete nodes.
- **Fold / unfold.** Any subtree can be folded into a summary node (a text abstract of its contents). The subtree is removed from the active context but preserved for later. Unfolding a fold restores the subtree in full.
- **Current view.** What is shown to the LLM each step is the active (unfolded) part of the graph plus summaries for the folded parts.

The LLM is prompted to maintain the graph as part of its action set, alongside its tool calls.

## How it works

Each step's action includes one or more graph operations plus (optionally) a tool call:

```
step N: unfold("design-decisions") ; tool("read_file", "src/api.py") ; add_node("new-plan", parent="root", ...)
```

The harness serializes the current active view into the LLM's context window. Folded subtrees appear as one-line summaries; unfolded ones appear in full. Node IDs are stable, so the LLM can reference an earlier plan by its ID across many steps.

Fold summaries are LLM-generated at fold time and cached. Unfold always restores the original content verbatim — so folding isn't lossy, just locally hidden.

## Why it matters

- **Memory becomes an action, not a background process.** Most harnesses summarize or evict context behind the model's back. Here the model knows what it kept and what it folded; it can choose to look again.
- **Fewer tokens per step at higher task success.** Folding keeps the active context small; unfolding is targeted when the task actually needs the detail.
- **Plug-and-play.** No training required — the whole mechanism is an inference-time wrapper. Works with any instruction-tuned model that can follow the graph-op schema.
- **Composes with minimal harness.** The three primitives of [minimal-harness.md](./minimal-harness.md) plus an editable graph handle most long-horizon tasks without further scaffolding.

## Gotchas & tricks

- **Fold summaries can mislead.** If the summary is wrong, the model may not know to unfold. Fold conservatively; unfold often.
- **Graph size can explode.** Without an eviction policy, the graph grows every step. A simple "keep most-recently-touched K subtrees active" works; aggressive variants train the model to evict.
- **Node IDs must be stable across steps.** Reshuffling IDs confuses the model's references.
- **Not a replacement for retrieval.** For millions of documents, retrieval-augmented generation still wins; context self-management handles the *agent's own working memory*, which is a different quantity.
- **Weak models can misuse the graph.** They either never fold (context blows up) or fold eagerly and never unfold (context becomes a list of opaque summaries). Prompting discipline matters.

## Sources

- Paper: *Self-Context: Graph-Based Context Self-Management for Long-Horizon Agents* — Wang et al., Xiamen University et al., 2026, arXiv 2612.01681.
