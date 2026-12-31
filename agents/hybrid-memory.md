# Hybrid Agent Memory (MemGist)
*Depth — a two-tier agent memory with an autonomous write/read policy.*

**TL;DR:** Long-running LLM agents need memory that neither drops important details (pure summarization) nor loses narrative coherence (pure retrieval). MemGist splits memory into two tiers — episodic (recent raw turns) and gist (older episodes compressed into short natural-language gists) — with a learned policy that decides, per turn, what to gist, when to re-expand a gist back to raw text, and what to drop. Reported gains over monolithic summarization and over pure-RAG retrieval on long-context agent benchmarks.

**Prereqs:** [README.md](README.md), [../fundamentals/dca.md](../fundamentals/dca.md)
**Related:** [../post-training/reasoning/long2short.md](../post-training/reasoning/long2short.md)

---

## What it is

A memory architecture for LLM agents that mixes two storage tiers and an autonomous policy to manage movement between them:

- **Episodic tier.** Recent turns stored raw — full user message, model output, tool calls, environment responses. Preserves every detail so the agent can quote and reason exactly.
- **Gist tier.** Older episodes compressed into short natural-language summaries. Loses detail but is dense enough that many episodes fit in the active context.
- **Policy.** A small decision loop (either rule-based with learned thresholds, or a tiny LLM classifier) that decides, each turn, which raw episodes to compress, which gists to re-expand back to raw on retrieval, and which stale regions to drop entirely.

The policy is *autonomous*: no per-deployment scripting. Users don't label "important" turns; the agent decides based on observed access patterns and content signals.

## How it works

The memory is a timeline of blocks. Each block is either episodic (raw text) or gist (summary + pointer to the raw log). A decision is made at each turn:

1. **On write.** Append the new turn to the episodic tier.
2. **On idle (or when context pressure rises).** The policy looks at the oldest episodic blocks and decides whether to gist them. Signals include time-since-last-access, semantic similarity to recent queries, and a learned "detail-dependence" score for the block's content.
3. **On retrieve.** For each candidate block relevant to the current query, the policy chooses raw (if episodic) or gist (if already compressed). For gists, it can optionally *re-expand* from the raw log into context if the query needs detail — otherwise the short gist suffices.
4. **On drop.** Stale regions (low similarity, old, never re-expanded) can be dropped from gist storage to bound long-term memory size.

The gist step is irreversible in active state (the raw log stays on disk) but the re-expansion path means a gist is not a lossy dead-end — it's a cheap default that can be upgraded.

## Why it matters

- **Agent memory is user-visible.** Unlike KV cache or RAG index, what the agent *remembers* is directly perceived. A two-tier design keeps the narrative thread (gists cover the whole history) and the detail (episodic for recent, re-expansion for older) at the same time.
- **Autonomous policy removes manual bookkeeping.** Prior agent memories often required users or developers to tag "important" turns. MemGist's policy decides itself, which is the only scalable route for consumer-facing agents.
- **Portable across backends.** The tier split is agnostic to vector stores, databases, or context-window strategies — it's a policy on top of whatever storage you already have.
- **Cheaper than monolithic summarization.** Gists cover older history without re-summarizing on every turn; episodic preserves the detail that recent reasoning needs.

## Gotchas & tricks

- **Gist quality is load-bearing.** A bad gist loses the exact facts the agent will later need. Gists should be verifiable against the raw log and use neutral language rather than paraphrase.
- **Re-expansion needs a budget.** If every retrieval re-expands, you're back to monolithic context. The policy's re-expand rate should be bounded (e.g. at most one re-expansion per turn, or tied to a context-budget headroom signal).
- **Stale drop is permanent.** Unlike gist, drop is final — the raw log goes too. Retention policy should be conservative by default and user-overridable.
- **Compare against vector-RAG carefully.** Pure RAG without a gist tier loses narrative continuity (retrieved chunks don't flow); pure summarization loses detail. The claim is that the two tiers together beat either in isolation, not that either tier alone is useful.
- **Watch for policy drift under adversarial users.** A user who steers the conversation to repeatedly touch the same block keeps it in episodic forever; combine with a hard cap per block.

## Sources

- Paper: *MemGist: Towards Autonomous Hybrid Memory for Large Language Models* — Liu et al., 2026 — arXiv [2612.45943](https://arxiv.org/abs/2612.45943).
