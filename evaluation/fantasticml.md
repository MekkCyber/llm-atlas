# FantasticML
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A 48-task benchmark of frontier ML research problems for coding agents. Every task is hand-designed and double-reviewed by domain experts, reimplements the competing methods up to current SOTA under one protocol (held-out data + transfer + scaling), red-teamed against reward hacking. Also ships a companion QA predictor (FanML-Alchemy, 128 questions) that forecasts an agent's benchmark score at correlation 0.92 without running it.

**Prereqs:** [livecodebench.md](./livecodebench.md), [humaneval.md](./humaneval.md)
**Related:** [codeforces-benchmark.md](./codeforces-benchmark.md) · [../post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md)

---

## What it is

Existing ML-research benchmarks for agents (MLE-Bench, MLAgentBench, auto-generated research tasks) have two structural problems:

1. **Baselines are frozen**. They compare against a snapshot of SOTA that quickly becomes outdated, and agents "win" by catching up to old baselines rather than pushing the frontier.
2. **Score thresholds are arbitrary**. Fixed cutoffs don't track the shape of each metric — closing the last 0.1 BLEU is not the same as closing the first 10.

FantasticML is a direct response. Every task is:
- **Expert-designed and expert-reviewed** (≥2 reviewers per task).
- **Spans active 2026 ML subfields** (LLMs, vision-language, agents, mech-interp, etc.).
- **Reimplements competing methods up to current SOTA** under one protocol, so an agent competes against a *living* baseline.
- **Evaluated on held-out data, transfer across settings, and scaling behavior** — not a single number.
- **Run in an isolated container** that verifies submitted code; each task is red-teamed against reward hacking.

## How it works

Task lifecycle:
1. **Design** — domain expert specifies a question, dataset, SOTA baselines.
2. **Peer review** — second expert verifies the question is non-trivial and the baseline set is complete.
3. **Harness build** — sandbox runs agent code, evaluates on held-out + transfer + scaling axes.
4. **Red team** — adversarial review to block reward-hack exploits before release.

**Scoring rule** (gap-to-limit): derived from SOTA histories of hundreds of benchmarks. For each metric, the paper estimates its theoretical / practical limit and measures what fraction of the *remaining gap* to that limit a result closes. Score is comparable across tasks and does not depend on fixed reference thresholds — so adding a new task doesn't require renormalization.

**FanML-Alchemy** is a 128-question QA dataset whose scores correlate at **0.92** with agents' mean task score across 46 tasks. Treat it as a cheap predictor of benchmark performance without the agent run cost.

## Why it matters

- **First ML-research benchmark with all three of**: expert verification, principled scoring independent of arbitrary thresholds, and competition against contemporary SOTA.
- **Honest discrimination between agents**: Claude Fable 5.2 wins on 34/48 tasks, other frontier LLMs on 11–30/48 tasks. The spread is wide, suggesting the benchmark is not yet saturated.
- **"Discoveries" are rare**: at least one model beats the best published method on 45/48 tasks, but expert reviewers note most wins are incremental combinations of existing techniques, not diagnostic contributions. So headroom exists on the "quality of discovery" axis even where the "beats SOTA" axis is near-saturated.
- **FanML-Alchemy**: ~0 cost predictor for ML-research agent capability. Useful to triage models before expensive benchmark runs.

## Gotchas & tricks

- **Scoring rule is per-metric-sensitive**: the gap-to-limit estimate relies on historical SOTA curves. New metrics without history have less reliable scores — flag as such.
- **Reward hacking risk is nonzero**: even with red-teaming, container escape, test-case overfitting, and exploit via submission-framework leakage have been reported in similar benchmarks. Treat high scores on individual tasks with suspicion.
- **Contemporary SOTA ages**: the benchmark version must update as SOTA shifts. Use the paper's official snapshot when citing a number.
- **FanML-Alchemy is a predictor, not a replacement**: it correlates well but does not catch every capability axis. Use for ranking, not for absolute claims.
- **Tasks are long-horizon**: budget wall-clock accordingly; a single task can run for hours.

## Sources

- Paper: *Fantastic ML Discoveries and Where to Find Them: Expert-Verified Evaluation of Agents at the Frontier of ML Research* — 2026 — [arXiv:2612.03329](https://arxiv.org/abs/2612.03329).
- Related: MLE-Bench, MLAgentBench, SWE-Bench.
