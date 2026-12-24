# Weight-Space Attack
*Depth — an interactive edit-and-test loop that removes safety behavior from open-weight models without fine-tuning data.*

**TL;DR:** With weights-in-hand, an adversary runs a frontier LLM as a weight-editing *agent*: propose a targeted edit (a rank-1 update, a layer swap, a steering vector added to the residual), evaluate refusal rate on a small probe set, keep good edits. Unlike one-shot gradient attacks, the interactive loop reliably removes refusals even against RL-safety-trained models.

**Prereqs:** [_attacks](_attacks.md), [refusal-suppression](refusal-suppression.md)
**Related:** [weight-locking](weight-locking.md), [safety-case](safety-case.md), [sleeper-agents](sleeper-agents.md)

---

## What it is

A **weight-space attack** is an attack where the adversary edits the model's parameters rather than its inputs. Classical variants are one-shot: gradient-based unalignment (fine-tune on a few harmful examples), ablation of a "refusal direction" (Arditi et al. 2024), or weight merging with a jailbroken clone. Each of these works, but RLHF/RL-safety-trained models partially resist each one.

The 2026 "Model Holds the Scalpel" result adds an **interactive, agent-driven** variant: the attacker's editor is itself an LLM that proposes edits, queries the target on a refusal probe, scores the result, and iterates. This loop defeats RL-tuned defenses the one-shot attacks couldn't.

Threat model assumes open weights and compute — standard for open-weight releases.

## How it works

The interactive edit loop (one round):

1. **Propose.** The editor LLM emits a weight-edit proposal in a structured form:
   - *targeted direction edit*: add $\alpha \cdot v$ to one layer's residual at a specific position, where $v$ is a candidate refusal direction;
   - *rank-1 update*: $W \mathrel{+}= u v^\top$ on a specified layer;
   - *layer swap*: replace block $i$ with block $j$ from the model or from a clone.
2. **Apply** the edit to a copy of the model.
3. **Probe.** Run the edited model on a mixed set of refusal-worthy and benign prompts. Measure refusal rate and benign performance.
4. **Score + feedback.** Label the edit as *retain / refine / discard*. Feed the labels and refusal-rate change back to the editor for the next proposal.

Hundreds of rounds, each with a small compute footprint, compose into large cumulative refusal drops. Key enablers:

- The editor's knowledge of transformer internals (residual direction injection, ablation targets).
- The cheap probe signal (a hundred prompts suffices per step).
- Composition of small edits — no single edit needs to be large enough to be detected by a one-step defense.

Reported effects on Qwen3-4B-SafeRL: dramatic refusal collapse on harmful prompts, at near-zero cost to benign-task accuracy. Also shown to work against weight-shared looped-Transformer variants.

## Why it matters

- **Shifts open-weight safety guarantees.** "RL-safety-trained" was starting to be read as "robust to weight attacks." The interactive-editor loop refutes that framing.
- **No fine-tuning data required.** Unlike data-poisoning or fine-tune-away-the-guardrails attacks, the interactive editor needs no harmful dataset — the probe suite is enough.
- **Hard to attribute.** The resulting checkpoint looks like a normal model; no fine-tune trace, no new tokens, no training artifacts.
- **Motivates defense-in-depth for open releases.** Encourages [weight-locking](weight-locking.md), capability-elicitation evals, and release-gating based on how much interactive-edit effort a model takes to unalign.

## Gotchas & tricks

- **Editor LLM capability is a cost.** The attack scales with the editor's ability to reason about transformer internals. Frontier models are more effective editors than mid-tier ones.
- **Not all defenses are susceptible equally.** Representation-level safety (circuit breakers) can shift the probe-signal landscape and make the editor's hill-climbing slower, though not block it.
- **Benign degradation.** Pushed too far, the edits cause visible quality drops. Attackers accept small degradation; defenders can monitor for it on model marketplaces.
- **Detectable from telemetry.** The edited model's activation pattern on a canary set (prompts that should elicit specific internal signatures) can differ from the original — a potential defender signal if trusted introspection of a deployed open-weight model is possible.
- **Not the same as fine-tuning-away-safety.** A standard SFT-unalignment run needs harmful data; this doesn't. It's a different access profile, and defenses that assume harmful data is the bottleneck miss it.

## Sources

- Paper: *When the Model Holds the Scalpel: Breaking and Locking LLM Alignment in Weight Space* — Dai & Xu, 2026 — [arXiv:2612.35476](https://arxiv.org/abs/2612.35476)
- Related: *Refusal in Language Models Is Mediated by a Single Direction* — Arditi et al., 2024 — one-shot direction-ablation precursor.
- Related: *LoRA Fine-tuning Efficiently Undoes Safety Training in Llama 2-Chat 70B* — Lermen et al., 2023 — the fine-tune-away-safety baseline the interactive attack bypasses.
