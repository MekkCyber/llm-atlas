# LiveGeneBench
*Depth — one specific benchmark, grounded in its source paper.*

**TL;DR:** A 71-task benchmark drawn from human genetic discoveries made *after* 2022, executed inside a sandbox that caps the agent's knowledge sources at pre-2022 material. Two tracks: genome-wide novel-disease-gene nomination and coding/non-coding variant prioritization. The strongest of 16 tested agent systems passes 53.8% of the 65 tasks that require both correct predictions and mechanistic explanations.

**Prereqs:** [../data/decontamination.md](../data/decontamination.md)
**Related:** [README.md](README.md), [../agents/README.md](../agents/README.md)

---

## What it is

A contamination-controlled evaluation for "scientist agents" in human genetics. The design question: can an agent *re-derive* a post-2022 discovery when its knowledge horizon is locked to pre-2022 sources?

Tracks:

- **Genome-wide novel-disease-gene nomination** — given a disease and genome-wide data, produce a short ranked list of candidate genes.
- **Variant prioritization** — given a disease and a candidate region, rank coding and non-coding variants by likely functional impact.

Scoring requires both the right prediction and a plausible mechanism; the paper reports 65 of 71 tasks as requiring both.

---

## How it works

Each task provides raw inputs (sequencing summaries, functional assays, prior literature cutoffs) and a sandboxed research environment: web access restricted to pre-2022 captures, pre-2022 tool versions, pre-2022 ontologies. The agent is free to run whatever analyses it wants within that envelope.

Submissions are scored by biologist reviewers on two axes:

1. **Prediction correctness** — does the output match the post-2022 ground-truth discovery?
2. **Mechanistic plausibility** — does the explanation ground the prediction in observable data (not a cite of the post-2022 paper)?

Agents that pass prediction but fail mechanism are flagged as "retrieval-shaped" rather than "scientist-shaped."

---

## Why it matters

- **Contamination mitigation at scale.** Frontier LLM training data covers most published science; retrospective benchmarks are suspect by default. Prospective-cutoff benchmarks with enforced sandboxes are the strongest counter.
- **Abstention and compute-loop metrics** are first-class signals, not afterthoughts. An agent that abstains cleanly under ambiguity is more valuable than one that confabulates; an agent that burns compute in loops is a scaling liability.
- **Mechanistic scoring** separates recall-shaped agents from reasoning-shaped ones.

## Gotchas & tricks

- **Sandbox leakage** is the Achilles' heel. Pre-2022 proxies can still cite post-2022 preprints in reviews; the harness has to filter.
- **Discovery churn.** Some post-2022 "discoveries" are later overturned. The benchmark has to handle retractions on refresh.
- **Author overlap.** Pre-2022 publications by the discovery authors sometimes hint at the result. The harness flags these for conservative scoring.
- **Non-coding tasks** are consistently the hardest — most current agents are weaker here because training data is sparser.

## Sources

- Paper: *LiveGeneBench: Evaluating Autonomous AI Agents on Prospective Human Genetic Discovery and Mechanistic Translation* — Lu, Xiao, Wang, et al., 2026 — [arXiv:2612.34691](https://arxiv.org/abs/2612.34691).
