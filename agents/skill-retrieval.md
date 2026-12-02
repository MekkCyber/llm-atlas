# Agent-Oriented Skill Retrieval
*Depth — retrieving skills (functions, playbooks, APIs) during an agent's rollout, re-queried from the current state instead of the original user request.*

**TL;DR:** Classic tool / skill retrieval runs once, at the start, using the user's prompt as the query. That's wrong for long agent tasks — the capability the agent needs at step 10 is rarely the one it needed at step 1. Agent-oriented skill retrieval makes retrieval a repeated *meta-skill* the agent itself invokes, with queries derived from current state. Skill-Venus (Qwen3-Embedding-0.6B) trains an embedding model on ~100K synthesized agent tasks over a ~965K-skill library, reporting +6.3% end-to-end task score and –26.4% search-call count across three agent models.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md)

---

## What it is

A retriever (typically a bi-encoder / embedding model) trained to score skills given an *agent-generated* query drawn from its current trajectory, not the initial user prompt. The retriever is wrapped into a meta-skill: the agent can call `search_skill(current_state)` as often as it wants, and the search is cheap enough to be interleaved with execution.

Compare: tool-retrieval-at-start baselines (e.g. ToolBench retrieval) index tools by the user's request; by step N the retrieved tools may no longer be useful.

## How it works

1. **Trajectory synthesis.** Sample agent rollouts across a large skill repository (~965K skills in Skill-Venus's case; this scale is what forces retrieval in the first place). Label every retrieval call made during rollout with three signals: `relevance` (was the returned skill applicable?), `adoption` (did the agent actually call it?), `progress` (did it advance the task?).
2. **Query → skill pairs.** Harvest (agent-query, skill, label) triples from the rollouts.
3. **Contrastive training.** Train the embedding model with masked InfoNCE: for each anchor query, pull its positive skills together and push away in-batch negatives — but mask known positives out of the negative pool so progress-aligned skills don't poison each other.
4. **Benchmarks.** SkillBench-Venus-S (1K ranking queries) and SkillBench-Venus-E (250 end-to-end tasks) let you separate ranking quality from downstream agent gain.

## Why it matters

As agents gain access to thousands of tools (MCP servers, internal APIs, playbook libraries), the dense "give the LLM all tool descriptions" trick breaks: context blows up, attention over tool list degrades, and the right tool at step 10 wasn't salient at step 1. Agent-oriented retrieval closes the loop between the agent's evolving state and its capability pool — the retriever becomes part of the agent, not a preprocessor.

## Gotchas & tricks

- The three-way label (relevance / adoption / progress) matters. Training on relevance alone retrieves plausibly-matching but unused skills; progress-labeled pairs are the signal that correlates with end-to-end task score.
- Base embedding model quality transfers: Skill-Venus was initialized from Qwen3-Embedding-0.6B and most of its gain comes from the training signal, not the embedding architecture.
- Benchmark design: an end-to-end task benchmark is needed alongside pure ranking — a retriever with +12 Hit@1 but no end-to-end gain is a bad retriever.

## Sources

- Paper: Skill-Venus: Towards Agent-Oriented Skill Search — arXiv:2611.38132 — [AlphaXiv](https://www.alphaxiv.org/abs/2611.38132)
