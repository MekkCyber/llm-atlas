# SAND (Steerable Activation Nudge Decoding)
*Depth — decode-time router that uses an activation steering vector to decide when to think.*

**TL;DR:** Weight-space programming (training-free steering vectors or weight edits) does not close the accuracy gap between a hybrid model's non-thinking and thinking modes — best case ~2 pts out of ~8 on Qwen3-1.7B GSM8K. SAND repurposes steering: decode two non-thinking drafts in parallel, one steered by a "thinking nudge," and invoke full thinking only when they disagree. Closes **87–104%** of the gap at up to **41%** fewer tokens.

**Prereqs:** [attention](../fundamentals/attention.md), [long-cot-rl](../post-training/reasoning/long-cot-rl.md)
**Related:** [interpretability/README](../interpretability/README.md), [long2short](../post-training/reasoning/long2short.md)

---

## What it is

A decoding-time routing method for hybrid models that can run in two modes (non-thinking and thinking). Instead of using activation steering to simulate thinking, SAND uses it as a *signal*: does the steered output disagree with the unsteered output on this prompt? If so, invoke real thinking.

## How it works

Given a hybrid model and a pre-computed "thinking nudge" steering vector `v`:

```
draft_a = decode(prompt, non_thinking)            # baseline
draft_b = decode(prompt, non_thinking, steer=v)   # steered toward thinking
if answer(draft_a) == answer(draft_b):
    return draft_a                                # confident: don't think
else:
    return decode(prompt, thinking)               # disagreement: actually think
```

Both drafts are cheap (non-thinking mode). The expensive thinking rollout is only invoked on the subset of prompts where the steering vector flips the answer, which empirically correlates with problems where thinking would have mattered.

The nudge vector itself is computed from activation differences between thinking and non-thinking traces on a small calibration set — the standard activation-steering recipe.

## Why it matters

- **Thinking is expensive.** Long-CoT RL models pay 3–10× the tokens vs non-thinking. Blanket routing to thinking leaks budget; blanket avoidance leaks accuracy.
- **Steering alone doesn't cover the gap** (prior weight-space programming baseline closes ~25% of it). SAND reaches 87–104% of thinking-mode accuracy on three hybrid models across GSM8K and MATH-500.
- The Apple Silicon implementation (QuickSAND) runs **1.4–2.9×** faster than full reasoning.
- An elegant hybrid of interpretability (what does the steering vector encode?) and efficient inference (when do we need to think?).

## Gotchas & tricks

- **Agreement check granularity.** The paper uses extracted answers (final numeric / short-form). For longer-form tasks, the agreement criterion is less clean.
- **Nudge-vector drift** across model versions: a vector calibrated on one checkpoint won't transfer to a fine-tuned descendant without re-calibration.
- Two parallel drafts cost memory, not latency, on modern inference stacks — budget accordingly.
- Not a substitute for thinking training — the hybrid model must already have a trained thinking mode for the fallback branch.

## Sources

- Paper: *Weight-Space Programming Doesn't Replace Thinking, But It Can Decide When to Think: Steerable Activation Nudge Decoding* — 2026 — [arXiv:2612.35187](https://arxiv.org/abs/2612.35187)
