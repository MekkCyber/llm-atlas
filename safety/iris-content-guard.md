# Iris Content Guard (ICG)

*Depth — an open-weight safety classifier that scores a conversation across 14 harm categories in one forward pass.*

**TL;DR:** Reflection's Apache-2.0 safety classifier. One forward pass of a **pruned MoE** (28.7B total / 3.2B active) returns **14 continuous harm scores** over a (user turn, assistant response) pair — no policy prompt, no generated text. Trained with labeled conversations plus soft targets from a larger teacher. Continuous scores let deployment teams pick thresholds against a chosen false-positive budget. On the authors' ISE benchmark, higher F1 than seven open guardrails at 2–14× less compute per item; at 5% FPR, catches **78.6% of harmful requests** and **93.2% of harmful responses**.

**Prereqs:** [../architectures/_moe](../architectures/_moe.md)
**Related:** [cot-monitoring](cot-monitoring.md), [activation-monitoring](activation-monitoring.md), [_attacks](_attacks.md)

---

## What it is

A guardrail model designed for deployment in front of (or alongside) a chat model. Each (user, assistant) pair is run through ICG once and yields 14 scores (one per harm category); a deployment policy maps thresholds-per-category to allow / review / block decisions.

Three deliberate choices:

1. **No policy prompt.** Policies drift across projects. ICG bakes the harm taxonomy into the weights so deployments don't rewrite prompts.
2. **No generation.** The classifier's forward pass is one shot; latency is bounded and predictable, which lets it sit in the request path.
3. **Pruned MoE.** 28.7B total params but only **3.2B active per token** — significantly cheaper per request than running a generalist chat model as a judge.

## How it works

### Model

Pruned MoE: start from a larger dense or MoE base and prune experts/heads under a calibration loss, then fine-tune. The result keeps the capacity needed for the classifier's discriminative task while shedding what a guardrail does not need.

### Training signal

Two sources, combined:

- **Labeled conversations** — annotated across the 14-category taxonomy. Hard labels drive the main loss.
- **Teacher soft targets** — a larger model's probabilistic judgments over the same inputs. Provides a denser signal, acts as an implicit regularizer, and lets ICG inherit nuance a smaller labeled set would miss.

### Output: continuous scores

For each category $c \in \{1, \ldots, 14\}$, the model emits $s_c \in [0, 1]$. Policy layer thresholds $\tau_c$ and composes decisions per route ("block if $s_c > \tau_c$ for any c in high-severity set", "review if any $s_c > \tau'_c$", etc.). Continuous scores let different deployments pick different operating points without retraining.

### Evaluation

- Internal benchmark (ISE): higher F1 than seven open safeguard and general-purpose models; 2–14× less compute per item.
- At a **5% false-positive limit**: 78.6% catch rate on harmful requests, 93.2% on harmful responses.
- Also leads specialized classifiers across ten public safety benchmarks.

## Why it matters

- **Guardrails at serving-tier cost.** 3.2B active params per request is small enough to run inline without bloating latency.
- **Open weights under Apache 2.0.** Anyone deploying an LLM can run this instead of calling a frontier API per turn.
- **Continuous scores are the right primitive.** Binary refuse/allow couples the model to one deployment's policy; continuous scores let each product decide.
- **A credible competitor to larger closed-source guardrails.** The F1 and FPR-calibrated numbers are consistent with that.

## Gotchas & tricks

- **Taxonomy is fixed to 14 categories.** New harm types or domain-specific risks need either an extra classifier on top or retraining. The 14 categories are a deployment choice to inherit, not customize at inference.
- **Soft targets can bake in teacher failure modes.** The larger teacher's biases on contested content flow into ICG; audit before shipping.
- **Thresholds are not symmetric.** The optimal $\tau_c$ for a highly skewed category (e.g. CSAM) is not the same as for ambiguous categories (self-harm). Calibrate per category.
- **Not a replacement for CoT monitoring.** [cot-monitoring](cot-monitoring.md) looks inside reasoning traces; ICG classifies observable turns. Both can run in parallel.
- **Inline latency budget.** 3.2B active is small, but inline *per turn* still adds p99 tail. If your product is latency-sensitive, run ICG asynchronously and only hard-block on the next turn.
- **Don't confuse pruning for capability loss.** The MoE was pruned under the classifier objective, not as a generalist. ICG is excellent at scoring, not useful for other tasks.

## Sources

- Paper: *Iris Content Guard: Conversation Review at Scale* — Proud et al., Reflection, 2026 — arXiv:2611.36611. Describes the architecture, training, taxonomy, and ISE + public-benchmark results.
