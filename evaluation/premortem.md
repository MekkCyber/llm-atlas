# PreMortem
*Depth — benchmark for LLM judges on the payoff of agentic code changes, across 448 changes in 62 performance/ML/GPU tasks.*

**TL;DR:** LLM-as-judge for *agentic code changes* is the regime where a judge has to predict future *payoff* of a change given prior context — not just rate code quality. PreMortem is a benchmark of 448 code changes an autonomous agent proposed across 62 tasks in performance engineering, ML, and GPU kernel optimization. Twelve LLM judges tested in pointwise / pairwise / listwise formats, with access to ideas / plans / diffs. Plans are where judges beat chance; pairwise selection is hard; judges bias toward later-in-sequence accepted changes; reasoning / web search / ensembling don't help; candidate ranking doesn't lower per-successful-change cost.

**Prereqs:** [README.md](README.md), [livecodebench.md](livecodebench.md), [../post-training/cot-reward-model.md](../post-training/cot-reward-model.md)
**Related:** [humaneval.md](humaneval.md), [codeforces-benchmark.md](codeforces-benchmark.md), [../post-training/_rewards.md](../post-training/_rewards.md)

---

## What it is

A judge benchmark targeting the hardest regime for LLM-as-judge: *predicting payoff* of agentic proposals before they are run. 448 changes an autonomous agent proposed while working 62 tasks in three domains:

- Performance engineering (make this program faster).
- Machine learning engineering (improve this training/inference script).
- GPU kernel optimization (rewrite this CUDA / Triton kernel).

Each change has a ground-truth *payoff* (did it measurably improve the target metric). The benchmark asks LLM judges to score, rank, or compare changes *before* execution, varying what information the judge sees.

## How it works

Three evaluation axes:

- **Format.** Pointwise (score each change independently), pairwise (compare two changes), listwise (rank a list).
- **Information.** Judge sees the raw *idea* (one-line proposal), the *plan* (structured implementation plan), or the *diff* (actual code change).
- **Judge.** 12 LLM judges from various providers and sizes.

The critical scoring signal: can the judge's predictions filter out losing changes without discarding winning ones, or help an agent spend less compute per successful change?

Key findings:

- **Plans are the sweet spot.** 11/12 judges beat chance pointwise *when given plans*. Ideas are too sparse; diffs are too local.
- **Pairwise selection is hard.** Judges often disagree with ground-truth payoff on head-to-head comparisons.
- **Later-in-sequence bias.** Judges systematically favor later changes that build on earlier accepted ones — a real bias, not just a signal. Including task history as context reduces this bias for 3 tested judges.
- **Scaling judge capacity doesn't help.** Extra reasoning, web search, and ensembling give no significant gains.
- **Ranking doesn't lower cost.** Picking the top-ranked candidate per round doesn't reduce the agent's cost per successful change.

## Why it matters

A sobering counterweight to "add an LLM judge to filter rollouts". For coding-agent RL and tool-use pipelines in general, PreMortem shows current judges don't yet pay for themselves as rollout filters. Two downstream implications:

- **Reward design for coding-agent RL.** Don't substitute an LLM judge for actual verifiers (unit tests, benchmarks). The judge isn't yet accurate enough at predicting payoff.
- **Scaling judges is not the answer.** Ensembling and tool use don't close the gap — the limitation looks structural, not capability-bound.

## Gotchas & tricks

- **Payoff is domain-specific.** Performance engineering uses wall-clock; ML uses accuracy; GPU kernel uses throughput. Judges must handle metric heterogeneity.
- **Plan-format judge pipelines need the agent to actually produce plans.** Most agents jump to code; adding a mandatory plan step is a prerequisite to using this kind of judge.
- **The later-in-sequence bias is attackable.** A verifier that adds a change late in a session may be judged more favorably than the same change early. Mitigation: randomize change order shown to the judge.
- **Not a replacement for reward hacking detection.** Judges that fail at payoff prediction may still succeed at catching obvious hacks; the two tasks are different.

## Sources

- Paper: *PreMortem: Predicting the Payoff of Agentic Code Changes* — 2026 — [arXiv:2612.21234](https://arxiv.org/abs/2612.21234)
