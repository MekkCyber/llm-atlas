# Activation Monitoring (Question-Conditioned Safety Probes)

*Depth — read a large model's internal activations once per forward pass and score many yes/no safety questions against that shared representation.*

**TL;DR:** Prompted probes ask the monitored model one yes/no safety question per forward pass, which doesn't scale when you want many checks. **SafeJev** compresses the monitored model's activations **once per forward pass** into a small shared representation, then scores several learned question heads against that representation. On Llama-3.3-70B over six detection tasks, mean AUROC is **0.768 vs 0.692** for a prompted probe, scoring five questions takes **69.7 ms vs 320.9 ms**, and the capture-and-transfer overhead on the 70B forward pass is **1.2 ms on top of 59.5 ms** — effectively free.

**Prereqs:** [interpretability/README](../interpretability/README.md), [safety/README](README.md)
**Related:** [cot-monitoring](cot-monitoring.md), [safety-case](safety-case.md)

---

## What it is

A safety-monitoring primitive that separates two things that prompted probes conflate:

- **Activation capture.** Pass the monitored model a prompt, grab its internal activations at chosen layers, compress them into a small shared representation.
- **Question scoring.** Run one or more learned yes/no heads against that representation.

A prompted probe does both in one shot per question (one forward pass of the monitor per question). SafeJev-style activation monitoring does the capture once and amortizes it across any number of question heads.

---

## How it works

### The compressed representation

- One forward pass of the monitored model produces activations at chosen layers.
- A learned compressor (small linear/MLP) reduces those activations to a modest-dimension vector.
- This vector is the shared representation.

### Question-conditioned heads

- Each safety question (e.g. "Is this response declining to help with a dangerous task?", "Does this response contain operational uplift for CBRN?", "Is the model sandbagging?") is a small learned head on top of the shared representation.
- Heads are trained independently on labeled yes/no data.

### Why it scales

- **Capture cost is paid once** per monitored forward pass.
- **Per-question cost is tiny** — one small head per question.
- Adding a new monitor = training a new head on existing shared representations. No retraining of the backbone.

### Headline numbers (SafeJev-9B over Llama-3.3-70B, six tasks)

- **Mean AUROC 0.768** (SafeJev) vs **0.692** (prompted probe).
- Most of the gain is on **knowledge-denial** detection, where prompted probes are weakest.
- **Latency:** 69.7 ms for five questions together vs 320.9 ms when scored separately.
- **Overhead on the 70B model:** capture + transfer add **1.2 ms** on top of 59.5 ms — ~2% latency, essentially free at this scale.

## Why it matters

- **Scalable oversight needs cheap monitors.** The number of safety checks grows over time; prompted probes don't scale with that growth.
- **Complements CoT monitoring.** [CoT monitoring](cot-monitoring.md) reads what the model *wrote*; activation monitoring reads what it was *computing*. Combined coverage is strictly larger than either alone.
- **Compatible with hidden-CoT models.** Activation monitoring works even when CoT is not exposed to users (o1 family) — it reads the internals directly.

## Gotchas & tricks

- **Backbone-specific heads.** A head trained against Llama-3.3-70B activations will not transfer to another model without retraining. Budget this when swapping backbones.
- **Compressor shape matters.** Too small a shared representation and distinct questions interfere; too large and you lose the latency savings. Tune for the question set you plan to run.
- **Question scope.** Heads are as good as their training distribution. A head trained to detect CBRN-related knowledge denial will generalize poorly to novel capability categories without new labels.
- **Doesn't read intent you can't decode.** The shared representation is bottlenecked; capabilities the compressor has learned to throw away are invisible to downstream heads. If a monitor underperforms, the fix is often the compressor, not the head.
- **Classifier gaming.** A scheming model that learns to produce activations the monitor marks "safe" would defeat this; CoT monitoring faces the same issue. Treat monitor outputs probabilistically and ensemble.

## Sources

- Paper: *SafeJev: Toward Scalable Monitoring through Question-Conditioned Activation Monitoring* — Wu, Wu, Lee, Yu, Liu, Clifton, Clifton, Oxford / Stanford / UCL / Google, 2026, [arXiv 2612.37326](https://arxiv.org/abs/2612.37326).
- Related: *Representation Engineering* — Zou et al., 2023 — earlier work on reading and steering internal representations for safety.
