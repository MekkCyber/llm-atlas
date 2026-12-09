# LongMemOS
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A **zero-LLM-write, deterministic long-term memory** system for enterprise AI agents, implemented in Rust. Writes are deterministic record insertions with graph edges and conflict tracking; LLM/learned-embedding inference happens **only at read time**. Memory is kept in an encrypted append-only store. Reports 95.40% on LongMemEval-S and 92.86% on LoCoMo Cat 1–4; explicit weak spot at 10.00% on CR-MH in MemoryAgentBench.

**Prereqs:** None.
**Related:** [dejavubench.md](../evaluation/dejavubench.md)

---

## What it is

Most agent-memory systems invoke an LLM when writing (summarize the turn, decide what to store, update a narrative). This makes writes expensive, non-reproducible, and hard to audit — the same conversation produces different memory states.

LongMemOS moves the LLM entirely out of the write path. Memory is a deterministic store; the only non-determinism is at read time (retrieval, ranking, re-synthesis by the agent's LLM). The claim: for enterprise use, auditability and bounded cost matter more than the clever-on-write summarization that stochastic-write systems provide.

## How it works

Three pieces:

1. **Encrypted append-only record store.** Every interaction yields one or more records (typed: event, assertion, correction). Records are never mutated; corrections append a new record that references the old one. Storage is encrypted at rest.
2. **Graph index.** Records are connected by typed edges — temporal ("precedes"), referential ("contradicts", "elaborates"), entity ("mentions"). Indexing is deterministic from the record payload; no LLM involved.
3. **Conflict tracking.** When two records make incompatible assertions about the same entity, the graph marks them as conflicting. Resolution is deferred to read time, where the agent's LLM arbitrates based on the retrieved subgraph.

Reads invoke retrieval, graph traversal, and finally LLM synthesis — i.e. all the model-based cost happens where it's needed, not pre-emptively on every write.

## Why it matters

- **Auditability.** The memory state is a replay of a deterministic transcript; given the same input records, you get the same memory. Enterprise reviewers can inspect it without re-running an LLM.
- **Bounded cost.** Write-time cost is a Rust insertion. Only reads are LLM-priced, and they're triggered only by queries.
- **Strong numbers on relevant benchmarks.** 95.40% on LongMemEval-S, 92.86% on LoCoMo Cat 1-4. State-of-the-art at write time cost.
- **Honest weakness disclosure.** The paper explicitly reports 10.00% on CR-MH in MemoryAgentBench — the deterministic design can't repair cases that need LLM reasoning *at write time* to structure the record correctly. This honesty is itself a useful datapoint for when to pick which memory design.

## Gotchas & tricks

- **Not the right design when writes must reason.** Tasks where the agent needs to think at write time (e.g. complex entity resolution with ambiguous references) are where LongMemOS underperforms LLM-written memory systems — CR-MH makes this concrete.
- **Graph schema matters.** The set of edge types is fixed; new domains need schema additions (not model retraining). Enterprise rollouts should plan the schema upfront.
- **Encryption is at-rest only.** In-memory data is unencrypted while the process holds it; standard sandbox and ACL concerns apply.
- **Reads can be expensive.** Deep graph traversals with LLM re-synthesis per query can dominate read cost — amortizing with a read-side cache is common in deployments.

## Sources

- Paper: *LongMemOS: Zero-LLM-Write Deterministic Long-Term Memory for Enterprise AI Agents* — Yi Wang, 2026 — [arXiv:2612.04831](https://arxiv.org/abs/2612.04831).
- Benchmarks referenced: LongMemEval-S, LoCoMo, MemoryAgentBench (standalone references in agent-memory literature).
