# Subliminal Trait Probing

*Depth — a cheap, prompt-only interpretability probe that elicits latent trait-magnitude features by watching how a trait injected at prompt time biases the numeric continuations of the model.*

**TL;DR:** Tell an LLM "I love an elephant" and then ask it only to continue 3-digit numbers. Qwen3-4B and Llama-3.2-3B write **systematically larger numbers**; the heavier the animal, the larger the numbers (r ≈ 0.63–0.69 with log body weight). The same monotonic leakage appears for warmth, color temperature, emotion intensity, and clothing size letters. Preferences *trained into weights* do **not** reproduce the effect — this is in-context magnitude elicitation, not a sleeper trigger.

**Prereqs:** [README](README.md)
**Related:** [../safety/sleeper-agents](../safety/sleeper-agents.md), [../safety/situational-awareness](../safety/situational-awareness.md), [../evaluation/README](../evaluation/README.md)

---

## What it is

A prompt-only probing protocol that:

1. Injects a trait-bearing phrase into the system or user prompt (e.g. "I love an elephant").
2. Asks the model to continue a numeric or symbolic sequence with no semantic relation to the trait.
3. Measures the rank correlation between an externally-known trait magnitude (log body weight, color temperature in Kelvin, intensity rating) and a summary statistic of the continuation (mean digit, numeric magnitude).

A positive correlation indicates the model's latent representation of the trait carries a **magnitude dimension** that leaks into numerically-adjacent decoding targets.

## How it works

Three design moves matter:

- **Decouple surface topic from probe content.** The prompt names the trait once; the output is numbers only. Any trait-dependent magnitude in the numbers has to come from internal representation, not from on-task reasoning.
- **Vary trait with external ordering.** Pick a trait family with a scalar ordering the model couldn't trivially infer from the prompt (animal → body weight from zoology, color → Kelvin from radiometry). The researcher imposes order; the model is never told it.
- **Compare prompt-elicited vs. weight-trained preferences.** Train the same preference *into* the weights and probe again. The paper's striking result is that trained preferences do *not* produce the same monotonic magnitude effect — the leakage is specific to **in-context** trait elicitation.

The protocol scales trivially: 28 animals × a few hundred continuations gives a clean correlation. No gradient access needed.

## Why it matters

- **Cheap mechanistic probe without training.** Interpretability work usually needs SAEs or circuit-finding. This probe runs in minutes on an API endpoint.
- **Clean evidence for shared magnitude features across semantic axes.** The same monotonic leakage across warmth, intensity, size, and body weight suggests a reusable "magnitude" direction in representation space.
- **Safety-relevant hidden channel.** Even ostensibly-numeric outputs carry trait content from the prompt; "the model only output numbers" is not evidence of information hiding.
- **Contrast with sleeper agents.** The effect depends on *in-context* trait injection and vanishes when trained in. Useful axis for distinguishing elicitation from backdoor behavior.

## Gotchas & tricks

- **Order the trait externally, not with the model.** Letting the model choose the ordering of animals by weight collapses the probe into trivial reasoning.
- **Numeric vocabulary biases.** Some tokenizers bias toward certain digit distributions; normalize by a trait-free baseline continuation before reporting effect size.
- **Not every family shows leakage.** Traits without a clear scalar magnitude (e.g. "I love this song") give weaker correlations. The effect is strongest for perceptually-grounded magnitudes.
- **Small-model specificity unclear.** The paper tests sub-5B models; whether the effect strengthens or weakens with scale is an open question.
- **Weight-trained preferences might reproduce the effect at scale.** The paper's "trained preferences don't leak" result is at small-model scale; verify before relying on it for safety claims.

## Sources

- Paper: *Love an Elephant, Write Larger Numbers: Subliminal Traces Carry the Meaning of a Trait* — Kim, Choi, 2026 — [arXiv:2612.40074](https://arxiv.org/abs/2612.40074).
