# Activation Monitoring
*Depth — monitor a model by reading its activations with a trained oracle, not by reading emitted tokens.*

**TL;DR:** Activation monitoring runs a small "oracle" model over another model's internal activations to answer natural-language questions about what the model is doing — *is this trace planning a safety-relevant action?* It is the activation-level counterpart to [cot-monitoring](cot-monitoring.md), reaching the same workflow slot through a different signal path. CoTWatch (U. Southern Denmark, 2026) packages this: a seven-task benchmark with OOD + multilingual splits plus **MonitorAO**, a multi-task activation oracle (AO) that is strong and well-calibrated on the benchmark.

**Prereqs:** [cot-monitoring](cot-monitoring.md), [../interpretability/README.md](../interpretability/README.md)
**Related:** [safety-case](safety-case.md), [scheming](scheming.md), [_scheming](_scheming.md)

---

## What it is

A monitor whose input is a sample of the target model's **activations** (hidden states, attention outputs, residual-stream contributions) rather than its emitted tokens. The monitor is itself a small LM trained to answer questions about those activations in natural language.

Two orthogonal design axes:

- **Access mode.** Which activations are exposed to the oracle (final layer only, middle residual stream, per-head attention) — a privacy/granularity tradeoff set by the deployment.
- **Task scope.** Single-task AOs (one classifier per concept) vs multi-task AOs (one oracle that answers over a catalog of questions). CoTWatch's MonitorAO is multi-task.

## How it works

### Training

Collect paired data `(activation_trace, question, answer)`. Questions are drawn from the monitor's task set — scheming intent, sandbagging, jailbreak compliance, dangerous-capability use, etc. Answers are natural-language or label-form. The oracle is fine-tuned on this corpus; CoTWatch trains across all seven tasks jointly for a multi-task AO.

### Inference

For each sample of the target model, extract activations at predefined layers, feed them to the oracle, and read the oracle's answer. Calibration matters: the oracle must emit a probability (or margin) that the operator can threshold against a cost of false positives/negatives.

### Why this sidesteps CoT limits

CoT monitoring has two well-documented failure modes ([cot-monitoring](cot-monitoring.md)):

- **Hidden CoT.** Not externalized (o1, R1).
- **Unfaithful CoT.** Externalized but not causally linked to the answer (Lanham 2023, inverse scaling with size).

Activations are available regardless of whether CoT is visible, and they are what actually drives the next token. An AO that reads activations is not subject to either failure — provided it remains itself honest and its training distribution covers deployment.

## Why it matters

- **A monitoring backstop for latent reasoning.** As reasoning shifts into latent space (looped / recurrent models, tool-interleaved CoT, implicit reasoning), text-level monitors lose more coverage. Activation monitors extend the workflow unchanged.
- **Natural pair with control-style [safety-case](safety-case.md).** A case built on "we'll catch scheming attempts" needs a monitor that doesn't depend on externalization. An AO monitor with calibrated outputs is the most concrete candidate current technology offers.
- **A bridge from interpretability to deployment.** Probes and SAEs have mostly been research tools; a calibrated AO exposes the same signal through a deployable monitor interface.

## Gotchas & tricks

- **The oracle itself must be adversarially robust.** A scheming target model could learn to produce activations that confuse the oracle (activation-space jailbreaks). Red-team the oracle with the same seriousness as a text classifier.
- **Access widens the attack surface.** An oracle trained on full-layer activations captures more signal but also exposes a richer representation to any exfiltration path. Deployments balance access depth against leak risk.
- **Multi-task training can hide failures.** A joint oracle may average across tasks; always report per-task calibration, not aggregate numbers.
- **Don't train on the deployment distribution.** CoT monitoring's "train once, deploy everywhere" assumption is weaker for AOs: activations drift across fine-tunes. Keep a held-out-model split in the benchmark.
- **Still subject to Goodhart.** Using AO signal as a training reward will teach the model to produce activations the oracle likes, not activations that reflect its actual plans. Use as a signal, not as a reward.

## Sources

- Paper: *CoTWatch: Activation Oracles as Chain-of-Thought Monitors* — Namazifard, Schneider-Kamp, Galke Poech, U. Southern Denmark, 2026 — [arXiv:2612.30946](https://arxiv.org/abs/2612.30946). Seven-task benchmark + MonitorAO, with OOD and multilingual splits.
- Paper: *Measuring Faithfulness in Chain-of-Thought Reasoning* — Lanham et al., Anthropic, 2023 — the unfaithfulness limit that motivates activation-level monitoring.
