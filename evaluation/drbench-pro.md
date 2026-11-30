# DRBench Pro

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A knowledge-centric benchmark for **deep-research agents**. An automated pipeline builds knowledge trees from Wikipedia and samples subgraphs to generate research queries + evidence-grounded rubrics. Each rubric corresponds to a relation in the tree, so scoring measures **breadth** (how many directions covered) and **depth** (how many hops along each direction) separately; overall score is their geometric mean. 144 cases × 24 domains × 44,102 rubrics; best agent reaches **57.04% overall coverage**.

**Prereqs:** [../agents/_computer-use-benchmarks.md](../agents/_computer-use-benchmarks.md) (adjacent benchmark class)
**Related:** [../post-training/rlvr.md](../post-training/rlvr.md), [../evaluation/README.md](README.md)

---

## What it is

Prior deep-research benchmarks (GAIA, HLE, FRAMES) score reports by pairwise LLM-judge preference or by answer-extraction accuracy on a few named facts. Neither measures *whether the report covers the relevant knowledge structure*. DRBench Pro's contribution is to **anchor rubrics in a knowledge graph**: each rubric is one relation ("city X has mayor Y") drawn from a Wikipedia subgraph, and the aggregate over a rubric set reveals which knowledge directions the agent explored and how deeply.

## How it works

Pipeline:

1. **Build knowledge tree.** For each source topic, pull a local subgraph of Wikipedia entities and relations.
2. **Sample subgraph.** Cut a shaped subgraph (e.g. 3 major directions × 4 hops per direction) — this shape fixes the breadth and depth axes.
3. **Generate query.** Produce a natural-language research query whose correct answer entails the subgraph's relations.
4. **Generate rubrics.** One rubric per relation in the subgraph, templated against the relation's canonical form.
5. **Score.** The agent's report is parsed by an LLM judge against each rubric; result = pass/fail per rubric. Breadth = fraction of major directions with ≥1 rubric passed; depth = average chain length of passed rubrics per direction; overall = geometric mean of breadth × depth.

The geometric mean is the key design choice: it punishes reports that are wide but shallow (list everything one paragraph each) and reports that are deep but narrow (one obsessive deep-dive).

## Why it matters

- **Structured coverage replaces opaque LLM-judge scores.** LLM pairwise preference conflates fluency, format, and knowledge. Rubric-based grading is interpretable and reproducible.
- **Breadth-vs-depth is explicit.** Agents can be tuned toward breadth or depth with transparent trade-off numbers.
- **44K rubrics.** Large enough that overfitting to a few test cases is hard; small enough that an agent's report can be scored in minutes.
- **Rubric judgments agree with human annotators.** The paper reports high agreement, which de-risks LLM-judge scaling.
- **Target for RL post-training.** Rubric pass/fail is exactly the shape of a verifiable reward — expect RL recipes trained against DRBench-Pro-style rubrics.

## Gotchas & tricks

- **Wikipedia-anchored means Wikipedia-biased.** Non-Wikipedia domains (frontier research, niche industries) aren't covered by the automated pipeline — a manual extension is needed for those.
- **Rubric phrasing can leak.** A rubric that reads "did the report mention X" can be gamed by surface mentions; the paper's evidence-grounded templates guard against this but not perfectly.
- **LLM judge ceiling.** If the judge is weaker than the agent being scored, rubric accuracy degrades. The paper's human-agreement numbers suggest the judge is strong enough for current agents, but this will drift.
- **Breadth requires knowing the breadth axis.** The sampled subgraph *defines* the correct set of directions. An agent that explores a different valid direction is penalized — a structural choice to debate.
- **Static benchmark vs live web.** Rubrics are built against a Wikipedia snapshot. For queries about fast-moving topics, agents that use current web data may disagree with the rubric for valid reasons.

## Sources

- Paper: *DRBench Pro: A Knowledge-Centric Benchmark for Professional Deep Research Agents* — Yan et al., 2026 — [arXiv:2611.34852](https://arxiv.org/abs/2611.34852).
- Related: *GAIA* — Mialon et al., 2023 — general-assistant benchmark that DRBench Pro is the research-agent successor to.
