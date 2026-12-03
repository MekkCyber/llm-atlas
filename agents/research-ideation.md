# Research Ideation from Literature Graphs
*Depth — literature-based ideation over a graph of (Insight, Problem, Paper) nodes with prior-work verification, as in InsightPro.*

**TL;DR:** Instead of putting whole papers in context, distill each paper into reusable **Insights** (findings + applicability conditions) and **Problems** (bottlenecks and limitations), each linked to its source paper. An ideation agent then walks the Insight graph — within or across research domains — proposes a mechanism to address a Problem, and verifies the result against prior-work search. One domain's export is ~100× smaller than its full-text corpus and fits in a single agent's context.

**Prereqs:** [README.md](./README.md), [../data/_data-curation.md](../data/_data-curation.md)
**Related:** [../evaluation/README.md](../evaluation/README.md) · [minimal-harness.md](./minimal-harness.md)

---

## What it is

A research-ideation agent that treats the literature as a graph:

- **Nodes.** `Insight` = "technique X does Y under conditions Z." `Problem` = "method W fails when U." Each node carries its source paper(s) and a domain tag.
- **Graph construction.** An extraction pipeline reads papers (256k in the source work) and emits Insight/Problem nodes per paper, clustered into research domains (856 in the source work).
- **Ideation procedure.** Pick a Problem → retrieve candidate Insights (same-domain and cross-domain) → propose a mechanism combining them → verify with at least three prior-work searches → emit an *Idea Card*. A multi-agent variant simulates a 6-author discussion-and-selection loop.

## How it works

Extraction is prompt-driven on each paper: identify the problem the paper attacks, the mechanisms it proposes, the conditions under which they apply, and the limitations acknowledged or revealed by follow-ups. Each extracted node links back to the paper, so an Idea Card can show its evidence trail.

At ideation time the agent is handed one domain's export (~100k tokens for the source work) and a Problem of interest. It searches the Insight graph (vector or symbolic), composes candidate mechanisms, then runs prior-work searches to check whether any combination it proposes has already been explored. Idea Cards that survive go into a shortlist; a selected card can be expanded into a Research Blueprint.

Evaluation uses an LLM-judge with rubrics for contribution, importance, conceptual novelty, literature novelty, soundness, and proposal quality. The reported InsightPro work shows judge-expert agreement comparable to expert-expert agreement.

## Why it matters

- **Right abstraction for RAG-over-papers.** Shipping whole PDFs into an agent wastes context on repeated background. Insight/Problem nodes compress exactly the mechanism-level information ideation actually needs.
- **Cross-domain mechanism transfer becomes computable.** Walking from a Problem in domain A to an Insight in domain B is a graph operation; whole-paper RAG rarely crosses domains cleanly.
- **Verifier is prior-work search.** Grounding novelty claims in explicit searches is cheaper and more honest than relying on the generator's memory.

## Gotchas & tricks

- **Extraction quality is the bottleneck.** Bad Insight nodes poison everything downstream. The source work spent significant prompt-engineering budget on this step.
- **LLM judges aren't the same as implementation checks.** The reported evaluation does not implement or test proposed ideas; it rates them with rubrics. Treat the top-of-the-list as "promising to try," not "known to work."
- **Domain tags are a modeling choice.** Clustering 256k papers into 856 domains draws arbitrary boundaries; cross-domain ideation only works if the cluster structure respects real transfer paths.
- **Judge-vs-expert agreement near 0.6 is not high.** It's comparable to expert-vs-expert, which is itself low; interpret ranking differences cautiously.
- **The system cannot generate new Insights outside its corpus.** Everything proposed is a recombination of what the graph already holds. Genuinely novel directions still need an original idea seeded from outside.

## Sources

- Paper: *InsightPro: Condensed Domain Knowledge as a First Step toward Autonomous Research* — 2026, arXiv 2611.40962 (Naver Lab / Einsia.AI / Tsinghua).
