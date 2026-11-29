# DRBench Pro
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A benchmark for deep-research agents (Perplexity DR, OpenAI Deep Research, Google DR) that grades reports by *knowledge coverage* against an automatically-constructed knowledge tree, instead of pairwise LLM-as-judge preference. 144 cases across 24 domains, 44,102 evidence-grounded rubrics. Best agent reaches 57.04% overall coverage — far from ceiling.

**Prereqs:** [mmlu](mmlu.md), [ifeval](ifeval.md)
**Related:** [os-omni](os-omni.md)

---

## What it is

A benchmark that evaluates long-form research reports on breadth and depth separately, by comparing them against a per-topic *knowledge tree* derived from Wikipedia. The pipeline builds the tree, decomposes it into leaf-level rubric items ("does the report mention X and cite evidence for it?"), and lets an LLM judge each rubric independently.

## How it works

1. **Build the knowledge tree.** For each query topic, start from the relevant Wikipedia article, recursively expand to linked subtopics, prune for scope. The result is a DAG of nodes where each node is a concept + a canonical evidence snippet.
2. **Decompose into rubrics.** Each leaf becomes a yes/no rubric: "The report should cover <node> and ground it in <evidence>." 44,102 rubrics total across 144 cases.
3. **Judge.** An LLM judge checks each rubric against the agent's report, returning yes / partial / no with a short justification. The authors validate that judgments correlate strongly with human annotations.
4. **Score.** *Breadth* = fraction of top-level nodes covered. *Depth* = average coverage within covered subtrees. *Overall* = weighted mix.

## Why it matters

Current deep-research evals collapse into "which report sounded better," judged by an LLM that can't tell depth from polish. Knowledge-tree coverage makes the failure mode legible — *missed these 40 subtopics* — and gives agents something concrete to train against or RL on. Separating breadth from depth is particularly useful: agents that are tuned for long reports often read as thorough while being shallow on every subtree.

## Gotchas & tricks

- **Wikipedia bias.** The tree is as good as Wikipedia's coverage of the topic. Niche technical or very recent topics will have under-populated trees — agents can hit high coverage on a thin tree and still be shallow.
- **Evidence grounding, not just mention.** Rubrics reward citing evidence, not just surfacing the node name. Agents that string together keywords without sources lose depth score.
- **Judge calibration drifts.** The breadth/depth metrics are only as stable as the judge model; the authors recommend locking the judge model version when comparing agents over time.
- **Not a long-horizon benchmark.** It evaluates the *report*, not the agent's research process. For process evaluation (steps taken, sources cited vs quality), use a complementary harness.

## Sources

- Paper: *DRBench Pro: A Knowledge-Centric Benchmark for Professional Deep Research Agents* — Yan et al., 2026 — [arXiv:2611.34852](https://arxiv.org/abs/2611.34852).
- Related: *DRBench* (predecessor), *ResearchArena*, *BrowseComp*.
