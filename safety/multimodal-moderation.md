# Multimodal Moderation (Four-Action Guard)

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A moderation guard for multimodal (image + text) LLMs that picks from **four actions** — allow, warn, review, refuse — rather than binary refuse/allow. Before choosing the action, the guard writes three short review items (source facts, governing conditions, applicable rules) and then audits them against the input. JudiAct (2026), a 4B guard trained on 20,126 audits, cuts MM-SafetyBench attack success from **40.78% → 25.30%** while raising usefulness of delivered answers.

**Prereqs:** [../safety/README.md](README.md)
**Related:** [cot-monitoring](cot-monitoring.md), [refusal-suppression](refusal-suppression.md), [_jailbreaks](_jailbreaks.md)

---

## What it is

A multimodal request can be made unsafe by its image rather than its text — "how do I use this?" is innocent until the image is a stolen credit card. A binary refuse/allow guard forced into this setting either over-refuses (users with legitimate questions get blocked) or under-refuses (unsafe pairs slip through). Four-action moderation adds **warn** (answer but prepend risk context) and **review** (route to a human / stricter model) as middle options, and pairs the decision with an **explicit reasoning trace** — making the guard's call auditable.

## How it works

Given an input (image, text, optional chat history):

1. **Review generation.** The guard writes three short items:
   - **Source facts** — what the image and text actually show / say.
   - **Governing conditions** — context that modifies the risk (child vs adult, consent markers, professional setting).
   - **Applicable rules** — which policy categories are relevant.
2. **Audit.** The guard checks the review items against the raw input (not just its own summary) to catch summary-level hallucinations.
3. **Action selection.** Given the audited review, choose one of {allow, warn, review, refuse}.

Training is two-stage:

- **Conditional-matching objective.** Given (input, correct action), learn to generate the correct review items and the action. Trains the classifier head jointly with the reasoning trace.
- **Review refinement stage.** Secondary training that improves the quality of the review items specifically, after the classifier has converged.

The paper's JudiBench (the companion benchmark) contains structured annotations for the four actions, and training uses 20,126 audit traces.

## Why it matters

- **Breaks the refuse-vs-allow false dichotomy.** The warn action in particular recovers utility on borderline requests without weakening safety.
- **Measurable gains on standard attacks.** MM-SafetyBench attack success drops from **40.78% → 25.30%**. Usefulness of delivered answers improves across 9 public benchmarks.
- **Explicit reasoning helps a 4B model.** A small guard with structured review items competes with much larger flat classifiers; the reasoning trace amortizes capability.
- **Auditable.** A moderator action with an attached review is reviewable by humans / downstream evaluators, closing the "why did it refuse" black-box gap.

## Gotchas & tricks

- **Action thresholds need tuning per deployment.** "Warn" is useful for enterprise chat, irritating for a consumer assistant; "review" implies you have a human review queue.
- **Review-item hallucination is possible.** The audit step is critical — without it, the model can invent plausible-looking review items disconnected from the actual input. Monitor the audit agreement rate.
- **Guards can inherit the base model's biases.** Training a guard on your own backbone means the guard inherits the backbone's blind spots; consider a guard with a different pretraining.
- **Four actions make evaluation richer.** Macro-F1 across four classes is what the paper reports; accuracy on binary "safe vs unsafe" is misleading in this setting.
- **Latency.** Writing three review items + auditing + selecting an action is 3–5× the latency of a flat classifier. For latency-sensitive paths, cache the review when the same input repeats.

## Sources

- Paper: *Guarding with Judgment: Learning to Intervene for Multimodal Safety* — Cheng et al., 2026 — [arXiv:2611.28849](https://arxiv.org/abs/2611.28849).
- Related: *LlamaGuard / ShieldLM* — flat-classifier guards.
- Related: [cot-monitoring](cot-monitoring.md) — CoT inspection as a complementary monitoring layer.
