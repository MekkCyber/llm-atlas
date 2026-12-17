# CertMem — Certain-Answer Memory for LLM Agents
*Depth — a long-term memory that returns a value only when every consistent repair of the fact store agrees.*

**TL;DR:** Agent memories today assume each conflict among stored facts has a unique winner — "later wins," "trusted source wins." That falls apart when evidence only *partially* orders sources, when facts depend on other facts that changed, or when deletions are implicit. CertMem stores facts as **versioned entries under key constraints, dependency rules, and deletions**, induces a partial priority from source trust and valid time, and only returns an answer if every maximal consistent repair of the store produces the same value — otherwise it reports *undetermined*. Certain answers are provably write-order-independent and polynomial-time for rooted path queries.

**Prereqs:** [agents README](README.md)
**Related:** [post-training/rejection-sampling](../post-training/rejection-sampling.md)

---

## What it is

A memory substrate for persistent LLM agents, distinct from vector stores (similarity-indexed blobs) and RAG caches (document shards). CertMem stores **facts** — key-value tuples — with three kinds of structure:

- **Key constraints.** Which attribute sets uniquely identify an entity.
- **Dependency rules.** Which facts imply or require which others.
- **Deletions.** Explicit markers that a prior fact no longer holds.

Writes land as *versioned* entries with a source and a valid-time. Reads ask a stronger question than "which version wins?" — they ask whether the answer survives every consistent interpretation of the conflicting evidence.

## How it works

Given a query $q$:

1. Collect all stored versions that could answer $q$.
2. Build the set of **maximal repairs** — maximal subsets of versions consistent with key constraints, dependency rules, and deletions, respecting the partial priority (higher-trust and later-valid versions preferred).
3. Evaluate $q$ against each repair.
4. If *every* repair gives the same value → return it (a **certain answer**). If repairs disagree → return *undetermined*.

Certain answers are:
- **Sound.** Agree with any total order consistent with the partial priority.
- **Write-order-independent.** Reshuffling the write log doesn't change the answer.
- **Polynomial-time.** For rooted path queries over the fact graph.

## Why it matters

- **Agents persist.** A multi-day agent accumulates contradictory sources (user said X Monday, tool returned ¬X Thursday). "Latest wins" is often wrong when sources differ in trust and the latest came from a weak one.
- **Abstention is a primitive.** Returning *undetermined* lets the agent plan a resolution step (ask the user, re-query the source) instead of silently confabulating.
- **Fewer wrong answers.** Reported as substantially lower error than conflict-resolution baselines across three benchmarks, two agent harnesses, and three backbones — at lower token cost than reading the full context.

## Gotchas & tricks

- **Partial priority is the design input.** How sources are ranked (and when valid-time dominates trust) is problem-specific; the paper sketches generic choices but real deployments will need tuning.
- **"Undetermined" needs a downstream handler.** Agents must know what to do when the memory abstains — usually a clarification tool call or a user prompt.
- **Scales as the dependency graph.** Pathological cycles or dense dependencies can blow up repair enumeration; the polynomial-time guarantee is for rooted paths.

## Sources

- Paper: *CertMem: Towards Reliable Long-Term Memory for LLM Agents via Certain Answers* — Huang et al., 2026 — https://arxiv.org/abs/2612.24625
- Code: https://github.com/EonHao/CertMem
