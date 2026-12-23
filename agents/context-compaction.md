# Context compaction
*Depth — summarize the conversation to continue in a fresh window while kernel state stays alive.*

**TL;DR:** An agent action, not a background trick: the model *decides* to compact when nearing its context window. The conversation is summarized into a shorter prefix and continued in a fresh window, while any persistent kernel (Python interpreter, filesystem, browser session) stays alive across the boundary. A failed compaction ends the rollout with reward −1 during INTELLECT-4's RL — training it as a first-class, graded action.

**Prereqs:** [agents/README](README.md)
**Related:** [recursive-language-model](../architectures/recursive-language-model.md), [intellect-4 case study](../case-studies/intellect-4.md)

---

## What it is

A model-initiated context-management action in the recursive-language-model paradigm. Distinct from server-side context compression (lossy decoding tricks) because the *model* chooses when and what to compact, and the environment state (code kernel, files, tool sessions) is not compacted — only the chat context is rewritten.

## How it works

When the model decides it is approaching the window limit (or that irrelevant history is crowding working memory), it emits a compaction action. The harness:

1. **Snapshots** persistent state (Python kernel namespace, open file handles, in-progress tool sessions) — these are references kept outside the context.
2. **Summarizes** the conversation context down to the key facts, open subtasks, and references to the live state.
3. **Resumes** with the summary + a pointer to the preserved state as the new context prefix.

The Python kernel keeps running during this: variables remain in memory, imports stay loaded, background tasks aren't restarted. See [recursive-language-model](../architectures/recursive-language-model.md).

## Why it matters

- **Long-horizon agents overflow.** INTELLECT-4 targets agentic tasks that can run for hours with hundreds of tool calls; a single context window can't hold them.
- **Graded during RL.** Making compaction a trained action means the model learns when and how to summarize for its own downstream use, rather than a fixed heuristic.
- **Kernel-aware compaction.** By snapshotting live state outside the chat context, the agent doesn't lose work — only the memory of the chat conversation about that work. This is the key difference from naive "summarize history" approaches.

## Gotchas & tricks

- **Over-eager compaction** wastes capacity: if the model compacts too early, it loses detail it still needs.
- **Under-eager compaction** means the model fails when the window exhausts. Reward of −1 for failure is the training signal.
- **What to summarize matters.** The paper reports the compaction prompt structure as load-bearing; naive LLM-summary loses task-critical detail.
- **Kernel snapshot != full snapshot.** The model must remember what was in the kernel and reference it by name post-compaction; forgotten variables are effectively unused.

## Sources

- Paper: *INTELLECT-4* — Prime Intellect Team — 2026 — [arXiv:2612.35428](https://arxiv.org/abs/2612.35428)
