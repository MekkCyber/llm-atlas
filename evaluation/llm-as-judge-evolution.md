# LLM-as-Judge Evolution
*Depth — improve a judge LLM for open-ended tasks by mining preferences at points of judge disagreement and running depth-first search over judge prompts/structures, with the base model frozen.*

**TL;DR:** RLHF and agentic RL are bottlenecked by judge quality. EvalOpt-style methods improve the judge without retraining the base model: (a) **disagreement-based preference mining** — only pay for human labels on pairs where the current judge disagrees with itself or with a reference, maximizing information per label; (b) **depth-first evaluator evolution** — treat the judge's prompt/meta-program as a tree and search over edits, keeping edits whose held-out decisive-pair accuracy rises. Reported: 69.6% held-out accuracy across 19 domains, beating the seed judge and the GEPA baseline.

**Prereqs:** [../post-training/_rewards.md](../post-training/_rewards.md), [../post-training/cot-reward-model.md](../post-training/cot-reward-model.md)
**Related:** [README.md](./README.md) · [../post-training/_rl.md](../post-training/_rl.md)

---

## What it is

A method for evolving a judge/evaluator LLM — an LLM that scores or ranks responses to open-ended tasks — using human feedback as the signal, but keeping the base model's weights fixed. All of the optimization budget goes into the *judge prompt / meta-program*, not into gradient steps on the model.

Two coupled subsystems:
- **Preference mining.** Decide which pairs of responses to label.
- **Evaluator evolution.** Decide which edits to the judge's prompt to keep.

## How it works

### Preference mining

The naive approach labels random pairs. Disagreement-mining instead selects pairs where:
- The current judge disagrees with itself across prompt paraphrases, or
- The current judge disagrees with a reference judge (an older version, a different LLM, or a cheap heuristic).

A labeled pair resolves the disagreement and becomes a training signal. Information per label is much higher than for random pairs, which the current judge already handles.

### Evaluator evolution

The judge is defined by a prompt (and possibly a small program — "first decompose into criteria, then rate each"). The evolution step is a depth-first search over edits to that prompt:

1. Propose candidate edits (LLM-generated, seeded by held-out failures).
2. Score each edit on held-out decisive pairs (pairs where humans gave a clear winner).
3. Keep the top edit, iterate from it.

The search is depth-first (deep into each promising edit) rather than breadth-first, which the paper reports beats GEPA-style wider search on the same budget.

## Why it matters

- **Reward hacking at the judge level is the dominant failure of open-ended RL.** If the judge is wrong, the policy will learn to exploit *the judge*, not the task. Making the judge itself better-tested and better-calibrated attacks the problem at its source.
- **No base-model retraining.** The whole method is prompt-level and human-labels-level. Compatible with closed-API judges where weights aren't available.
- **Small human budget suffices.** Disagreement mining concentrates labels on the few pairs that actually resolve something. The reported scale is tens-to-hundreds of labels per step, not thousands.

## Gotchas & tricks

- **Disagreement mining can miss systematic bias.** If the judge is confidently wrong on a class of inputs, it never disagrees with itself there. Keep a small random-sample stream to catch that.
- **Depth-first search gets stuck in local maxima.** Occasional breadth or restart steps are necessary for long runs. The paper uses depth-first with limited breadth; pure depth-first drifts.
- **"Held-out decisive-pair accuracy" is not calibration.** A judge can be accurate on decisive pairs and still produce badly-calibrated scalar scores on borderline ones. Measure calibration separately if the downstream use is RL reward.
- **Judge evolution interacts with policy training.** If you evolve the judge during RL, the policy chases a moving target. In the reported setup the judge is evolved first, then frozen for RL.
- **Overfit to the decisive-pair pool.** The pool is the thing you mined; edits that look great on it may not generalize. Reserve a held-out pool that no evolution step ever touched.

## Sources

- Paper: *EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback* — Tian et al., Microsoft Research, 2026, arXiv 2612.02431.
- Related: GEPA (prompt-evolution baseline), [cot-reward-model.md](../post-training/cot-reward-model.md) (judge/reward-model crossover).
