# OpenPhysics-Bench
*Depth — autonomous-research benchmark on 50 physics tasks, 41 of them open problems with programmatic verifiers.*

**TL;DR:** A benchmark that measures *frontier-advancing* autonomous research in physics rather than textbook recall. 50 tasks across seven subdomains, 41 of which have no canonical answer in the literature — each task ships with a literature or verified-results reference and a programmatic verifier. 20 model/harness configurations are evaluated over 1,200 runs with a six-hour per-task budget; agents surpass the reference on 30 of 41 open problems and the benchmark catalogues 35 new scientific results found during evaluation.

**Prereqs:** [../agents/README.md](../agents/README.md), [aime.md](aime.md)
**Related:** [math500.md](math500.md), [livecodebench.md](livecodebench.md), [humaneval.md](humaneval.md), [mmlu.md](mmlu.md)

---

## What it is

A graded benchmark for *research-grade* physics problem solving. 50 tasks spanning seven subdomains (high-energy, condensed matter, astrophysics, soft matter, numerical methods, …). Nine tasks have canonical answers for calibration; the remaining **41 are open problems**: no single accepted answer, but each has (a) a literature baseline or verified result and (b) a *programmatic verifier* that scores a submitted answer against the reference and against physical constraints.

Agents get a six-hour wall-clock budget per task; configurations combine a frontier LLM with a research harness (tool use, Python, paper retrieval). Headline measurement: fraction of open problems where the agent's final submission *beats* the literature reference under the verifier.

## How it works

For each task the verifier takes a submission (numerical result, code artefact, or structured analysis) and returns a graded score plus a correctness flag. Scoring combines:

- Match against the literature/verified reference on quantifiable sub-metrics.
- Physics-constraint checks the task author pre-specified (conservation laws, dimensional analysis, known limits).
- A *novelty* channel for open problems: if the submission exceeds the reference, the verifier tags the task as "advanced" and records the new result.

The 1,200-run grid sweeps 20 (model, harness) configurations across all 50 tasks. Six hours per task is enough budget for multi-step tool use (literature search, Python simulation, iterative refinement) without being compute-trivial.

## Why it matters

Benchmarks like AIME, MMLU, and HumanEval top out on recall-style tasks; benchmarks like SWE-Bench measure engineering completion. OpenPhysics-Bench sits in a different regime: *produce a result that improves on the literature in a verifiable way*. Agents advance beyond references on **30/41** open problems and generate **35** new catalogued results — strong evidence that six-hour-budget harnesses already push frontier science in narrow subfields, and a credible way to detect research-grade capability jumps as models scale.

## Gotchas & tricks

- **"Beating the reference" is not peer review.** Verifier-passing novel results still need expert validation; the benchmark surfaces candidates, not confirmed discoveries.
- **Verifier scope sets the ceiling.** Each task's verifier encodes the author's view of what counts as a valid answer. A model that reaches the "right" conclusion by an unconsidered route may still fail.
- **Six-hour budget is a methodology knob.** Short budgets understate frontier-model capability; long budgets compound tool-use errors. Report-matched budgets matter for fair comparisons.
- **Open-problem framing shifts eval economics.** Unlike fixed-answer benchmarks, re-running OpenPhysics-Bench on a new model may produce *new scientific artifacts* that need separate publication handling.

## Sources

- Paper: *OpenPhysics-Bench: Measuring Autonomous AI Research at the Frontier of Physics* — 73-author consortium, 2026 — [arXiv:2612.18501](https://arxiv.org/abs/2612.18501)
