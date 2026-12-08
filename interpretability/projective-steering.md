# Projective Steering

*Depth — a two-step inference-time intervention that identifies causally relevant attention heads via activation patching, then steers them along a projective (component-direction) vector.*

**TL;DR:** Classical activation steering adds a direction vector to a layer's residual stream. Projective steering, instead, finds the specific heads that *causally* drive a target behavior (via activation patching) and projects their activations along a direction derived from in-situ causal attribution. In VLMs on directional-relation prediction ("left of", "above"), the method lifts accuracy without any finetuning, while leaving other behaviors intact.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../multimodal/README.md](../multimodal/README.md), [../safety/refusal-suppression.md](../safety/refusal-suppression.md)

---

## What it is

An interpretability-driven intervention with two moves:

1. **Causal localization.** Use activation patching to identify the small set of attention heads whose activations causally mediate the target behavior (here: directional-relation prediction in a VLM).
2. **Projective steering.** At inference, project each identified head's activation onto a learned direction that captures the target behavior and apply that component (not an additive vector to the whole residual stream).

The "projective" part is the key difference from classical additive steering: instead of nudging the entire residual stream by a vector $v$, you operate per-head on a specific component the identification step certifies as causal.

## How it works

Setup: a VLM that underperforms on directional-relation questions. Start with a small probe dataset where the ground-truth relation ("A is to the left of B") is known.

1. **Identify heads.** For each head $h$ in each layer $\ell$, run an activation patch from a correct-prediction run into a wrong-prediction run (and vice versa). Record the Δ-logit on the target relation. Heads that cause large shifts are the causal set.
2. **Extract a direction.** For the identified heads, compute a steering direction (difference-of-means between correct and wrong examples, or linear probe weights).
3. **Project and inject.** At inference, for the identified heads, project each activation onto the direction and amplify (or clamp to a target magnitude). Leave all other heads untouched.

Because the intervention is *localized* (only causal heads) and *projective* (a direction, not a full vector), it minimally perturbs other model behaviors.

## Why it matters

- **Train-free capability lift.** Known VLM weaknesses (spatial relations, counting, left/right) can be repaired without fine-tuning if the capability is bottlenecked at a small circuit.
- **Projective > additive when the direction is causal.** Additive steering risks pushing the residual stream off-manifold; projective steering edits only the component the heads already "think along."
- **Methodological template.** Patch to localize → extract direction → project to steer. The template generalizes to any VLM weakness that's head-mediated and direction-encodable.

## Gotchas & tricks

- **Probe-set bias.** The identified heads are only as general as the probe set. Narrow probes find narrow circuits; the lift may not transfer across phrasings.
- **Over-steering collapses outputs.** Push the projection amplitude too high and the model outputs the target relation regardless of the input. Calibrate on held-out validation.
- **Not every capability is head-mediated.** Capabilities that are spread across layers or encoded by MLP neurons are a bad fit — the projective step needs something to project onto.
- **Composes with additive steering.** Projective steering on causal heads, additive steering on the residual stream, are orthogonal — you can stack both for compound behaviors.
- **Different from LoRA.** LoRA adds *parameters*; projective steering touches only activations at inference. Zero training, zero weights added.

## Sources

- Paper: *Projective Steering of In Situ-Identified Attention Heads Improves Directional Relation Prediction in Vision-Language Models* — Stöhr, Kniesel, Ropinski, University of Ulm, 2026 — [arXiv 2611.38708](https://arxiv.org/abs/2611.38708).
- Related: *Representation Engineering* — Zou et al., 2023 — additive activation steering baseline.
- Related: *Refusal in Language Models Is Mediated by a Single Direction* — Arditi et al., 2024 — direction-based intervention in LLMs.
