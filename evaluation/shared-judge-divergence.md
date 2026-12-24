# Shared Judge Divergence (SDP)
*Depth — a metric that measures how much a panel of LLM judges systematically disagrees with humans while agreeing with each other.*

**TL;DR:** LLM judges often agree with each other more than with human raters. *That mutual agreement is partly bias.* **Shared Judge Divergence Percentage (SDP)** estimates the fraction of a judge panel's shared variance that is *not* explained by human preference, after correcting for human-rater noise. On 5 of 7 benchmarks, SDP is 19–48%.

**Prereqs:** [../post-training/cot-reward-model.md](../post-training/cot-reward-model.md)
**Related:** [../post-training/reasoning/orm.md](../post-training/reasoning/orm.md)

---

## What it is

An **LLM judge panel** is $J$ language models scoring the same outputs against the same rubric. "Agreement among judges" is an easy headline metric; it's also a misleading one. Judges can agree *with each other* for reasons orthogonal to the thing being measured — shared training data, shared style preferences, shared failure modes.

SDP decomposes the panel's variance into three pieces:

1. **Human-signal variance.** How much the panel's shared score tracks what humans actually prefer.
2. **Human-rater noise.** How much humans disagree with themselves (test-retest) and each other.
3. **Shared-but-unexplained variance.** The remainder: judge-side agreement that humans would *not* produce even at infinite rater count.

SDP is the ratio (3) / (1 + 3): of the judge panel's reliable signal, how much is not supported by humans.

## How it works

**Setup.** $J$ LLM judges score $N$ items. $R$ human raters independently score the same items (ideally with test-retest within rater).

**Decomposition.** For the panel's scores $s_{ij}$ (judge $j$, item $i$) and human scores $h_{ir}$ (rater $r$, item $i$):

- Estimate the panel's *consensus* score $\bar s_i$ (mean or weighted).
- Estimate the human consensus $\bar h_i$ and its noise floor $\sigma^2_h$ from inter- and intra-rater disagreement.
- Fit the explained-variance model: how much of $\mathrm{Var}(\bar s_i)$ is linearly predicted by $\bar h_i$, after accounting for $\sigma^2_h$.

$$\text{SDP} = \frac{\mathrm{Var}(\bar s_i) - \mathrm{Var}(\text{predicted}(\bar h_i))}{\mathrm{Var}(\bar s_i) + \mathrm{Var}(\text{predicted}(\bar h_i))}$$

(The exact form in the paper includes noise corrections; the shape is: judge-consensus variance minus the piece explained by human-consensus variance, normalized.)

SDP = 0 means the panel's shared signal is fully explained by humans (no mutual bias). SDP = 1 means the panel agrees entirely about something humans don't care about.

**Reported numbers.** Across 6 judges and 7 benchmarks: 19–48% SDP on 5 of 7 benchmarks. Common mitigations tested — diverse judge pool, pairwise framing, task-specific prompting — did not reliably shrink SDP.

## Why it matters

- **Audits RLHF / RLAIF reward models.** An LLM judge being used as a reward signal inherits its SDP. High SDP means the model is being trained toward judge consensus, not human preference.
- **Flags leaderboard bias.** Every "Model X beats Y on LLM-judge benchmark Z" claim should include an SDP estimate before being treated as a human-preference claim.
- **Diagnoses "agreement = truth" conflation.** Many eval papers treat inter-judge agreement as evidence of validity; SDP shows the two are *not* the same construct.
- **Actionable.** Unlike generic "judges are biased" warnings, SDP is estimable from a modest human-rater budget and gives a concrete number to improve.

## Gotchas & tricks

- **Needs test-retest humans.** Without a human-noise estimate, SDP and human-rater disagreement are confounded. Budget rater replication.
- **Judge pool diversity matters.** If the panel is five variants of the same base model, SDP measures within-family bias, not LLM-judge bias broadly. Mix model families.
- **Not a linear-predictor-only claim.** Some non-linear monotone human preferences (e.g. threshold effects) look like SDP under linear decomposition. Rank-based variants of the estimator are safer for ordinal rubrics.
- **High SDP ≠ useless judge.** A judge panel can have 30% SDP and still rank models in the right order most of the time — the bias may be a bounded shift rather than a sign flip. Pair with pairwise human validation on borderline comparisons.
- **Mitigations the paper tested don't help much.** Judge diversity, chain-of-thought judges, pairwise framing — in the 2026 study none reliably shrinks SDP. Suggests the bias lives in training-data overlap, not in prompting.

## Sources

- Paper: *Agreement Is Not Alignment: Measuring Shared Divergence in LLM Judge Panels* — 2026 — [arXiv:2612.36354](https://arxiv.org/abs/2612.36354) — introduces SDP and reports values across 6 judges × 7 benchmarks.
- Related: *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* — Zheng et al., 2023 — the foundational LLM-judge paper SDP critiques.
