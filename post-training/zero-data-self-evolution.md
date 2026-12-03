# Zero-Data On-Policy Self-Evolution (OPSE)
*Depth — self-evolve a reasoning model with no human problems and no reference answers, using majority-consistency of the model's own outputs as the verifier.*

**TL;DR:** OPSE trains a GRPO-style *synthesizer* that produces (problem, hint) pairs for the model to work on. The synthesizer's reward favors hints that **shift the student's predictions while preserving and strengthening its majority answer** — a self-referential consistency signal. The student then distills from the hinted teacher on those problems. One round improves four competition-math benchmarks by 1.5–3.3 pp across three model families; three rounds raise Qwen3-4B from 55.7 → 62.6 on average.

**Prereqs:** [grpo.md](./grpo.md), [rlvr.md](./rlvr.md), [rl-prompt-curation.md](./rl-prompt-curation.md)
**Related:** [rejection-sampling.md](./rejection-sampling.md) · [reasoning/long-cot-rl.md](./reasoning/long-cot-rl.md) · [_rewards.md](./_rewards.md)

---

## What it is

A self-play loop with no external data: the model manufactures its own curriculum and its own reward signal, under the constraint that the signal be grounded in *internal consistency* rather than an external judge.

Three ingredients:
- A **synthesizer** $\pi_s$ that writes (problem, hint) pairs.
- A **student** $\pi$ that attempts the problem, optionally conditioned on the hint.
- A **majority-consistency reward** that compares the student's unhinted and hinted answer distributions.

## How it works

The synthesizer is trained with GRPO. For a candidate (problem, hint) pair, sample $K$ student completions with and without the hint. The reward prefers:
- The majority answer *without* the hint to be well-defined (one answer gets most votes).
- The hint to shift the student toward a *stronger* majority (higher share for the top answer than before) while **preserving** that top answer. A hint that flips the majority to a different answer is penalized; a hint that strengthens the existing majority is rewarded.

Formally, let $p_0(a)$ and $p_h(a)$ be the empirical answer distributions over $K$ samples without and with the hint. The reward term rewards hints where $p_h(a^*) > p_0(a^*)$ for the no-hint majority answer $a^*$ and penalizes shifts of $a^*$ itself. This makes the model its own verifier: the "right answer" is the one the model is most consistent about without extra information, and a good hint should *reinforce* that answer across more samples.

After the synthesizer is trained, run the student through on-policy distillation from the hinted teacher on the synthesizer's chosen problems. Repeat.

## Why it matters

- **No gold labels, no judges, no fresh data.** The signal is purely internal consistency. For reasoning domains that already have strong base priors, this is enough to keep improving — at least for three rounds, as reported.
- **Majority-consistency is a soft verifier.** It avoids the usual self-play collapse where the model latches onto a pathological answer and reinforces itself. A hint that *flips* the majority is penalized, so the reward isn't "agree with yourself" but "become more coherent without changing your mind."
- **Compounds with other post-training stages.** OPSE sits downstream of SFT and doesn't replace RLVR when a verifier exists; it's complementary in regimes where ground truth is unavailable or the labeled pool is exhausted.

## Gotchas & tricks

- **Bounded by base-model priors.** If the base model's majority answer on a prompt is wrong, OPSE will reinforce the wrong answer. The method is "make yourself more consistent," not "make yourself correct." Spot-check held-out accuracy, not just internal consistency.
- **Synthesizer collapse.** Without the "preserve $a^*$" term, the synthesizer learns to write hints that flip answers (which is the trivially-high-reward behavior under naive objectives). The preservation term is load-bearing.
- **Hint-leakage.** If the hint contains the answer directly, every student sample agrees and reward spikes. A format check prevents trivial leakage; stronger leakage (paraphrased answers) is harder to catch.
- **Three-round gains are the reported ceiling.** The paper reports 3-round numbers; there's no evidence the loop keeps improving indefinitely. Treat as a fixed-depth recipe, not open-ended self-improvement.
- **Needs a strong base.** A model whose majority answer on competition math is random noise has nothing for OPSE to reinforce. Reported gains are on Qwen3-class bases.

## Sources

- Paper: *Zero-Data On-Policy Self-Evolution of Large Language Models* — 2026, arXiv 2612.00577.
- Related: [grpo.md](./grpo.md) (synthesizer's optimizer), [rl-prompt-curation.md](./rl-prompt-curation.md) (prompt-curator-as-RL ancestor).
