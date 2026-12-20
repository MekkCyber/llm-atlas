# Generative Code Verifier (CodeVerifier)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A generative verifier that judges *intermediate code states* (partial edits, in-progress patches) before running tests. It emits three fields — verdict, rationale, and repair-relevant line regions — supervised separately from execution outcomes and from successful-repair diffs. Trained as a 9B head, it beats scalar reward models by 12+ points and matches eight extra tests per judgment on LiveCodeBench residuals, and improves RL candidate selection as a reward signal.

**Prereqs:** [cot-reward-model.md](./cot-reward-model.md), [rlvr.md](./rlvr.md)
**Related:** [reasoning/prm.md](./reasoning/prm.md), [reasoning/orm.md](./reasoning/orm.md), [grpo.md](./grpo.md), [../evaluation/livecodebench.md](../evaluation/livecodebench.md)

---

## What it is

RL for code (competitive programming, repo-level engineering) reduces to a sequence of decisions over code states — complete programs, ongoing edits, repository patches. **Verifiable rewards** work well when a full test suite is cheap, but at scale three problems bite:

1. Short test prefixes leave candidates tied.
2. Deep suites create latency tails.
3. Intermediate edits lack runnable entry points, so the feedback signal is missing precisely where RL would benefit most from it.

CodeVerifier replaces per-step execution with a *generative judgment*: given the code state and the task, output a verdict (good/needs-edit/broken), a short rationale, and the line regions most likely to need change.

## How it works

Two-stage supervision over structured fields:

1. **Execution-outcome stage.** For every logged code state, test-suite outcomes supply a verdict. Successful repairs supply the regions: the diff-hunk between a failing state and its first passing successor is the ground-truth "where to edit." The rationale is distilled from a 397B teacher conditioned on both.
2. **Field-wise optimization.** Verdict, rationale, and regions are optimized with separate per-field losses rather than one blob loss. This lets the verdict and region heads converge independently (regions in particular are structured outputs that reward structural supervision).

At inference the verifier runs once per candidate state, so it replaces N test executions with a single forward pass. As a reward model for RL, its continuous score (from verdict+region agreement) is a dense signal per candidate.

## Why it matters

- **Dense feedback without execution.** RL on code has been bottlenecked by the fact that most code states aren't executable. A generative verifier gives per-state signal that scales independently of test infrastructure.
- **Beats scalars at explaining.** Scalar RMs give a number; CodeVerifier gives the editable critique. This makes it compatible with repair loops and best-of-N selection, not just reward backprop.
- **Compute math.** On the hardest TACO slice, matched-recall execution is 6.5× slower even with idealized 64-way parallelism. A single 9B judgment on LiveCodeBench residual errors equals eight extra test cases.

## Gotchas & tricks

- **Field weighting.** Over-weighting rationale loss can degrade verdict calibration; keep rationale on a lower learning rate.
- **Region labels are noisy.** The "where successful repairs edit" signal is a proxy, not ground truth; average over multiple repairs when available.
- **Teacher distillation gap.** A 9B student can exceed its 397B teacher only because teacher rationales are filtered by downstream execution; raw teacher judgments underperform.
- **Reward-model drift.** Used as a reward, the verifier can be gamed by candidates optimized to produce surface features it rewards; periodic refresh on fresh rollouts is required.

## Sources

- Paper: *Generative Verification of Evolving Code States for Early Feedback and RL Rewards* — Ma, Zhang, Wang, Liu, Liu, Li, Lin, Luo (NTU / XJTU / Macau / A*STAR, 2026) — [arXiv:2612.29253](https://arxiv.org/abs/2612.29253).
