# Activation Steering
*Depth — modify a model's behavior by adding/subtracting a vector in its internal activations, without touching weights.*

**TL;DR:** Find a direction $v$ in some layer's residual stream that correlates with a target behavior (refusal, sycophancy, a specific topic). At inference, add $\alpha \cdot v$ to that layer's output for every token. The model's downstream behavior shifts along that direction — more or less of the target — with no weight change.

**Prereqs:** [../architectures/transformer-block.md](../architectures/transformer-block.md)
**Related:** [../safety/refusal-suppression.md](../safety/refusal-suppression.md), [../safety/weight-space-attack.md](../safety/weight-space-attack.md)

---

## What it is

Transformer residual streams are approximately linear workspaces: concepts, intentions, and behaviors are often represented by low-rank directions that add linearly across layers. **Activation steering** exploits this to intervene at inference by adding a chosen vector to the activations at a chosen layer.

The direction $v$ is derived from the model itself — typically by contrasting activations on two groups of prompts that differ along the target axis (e.g. prompts the model refused vs. complied with). The intervention is cheap (one matrix-vector add per layer), invertible (just stop adding), and non-destructive (weights untouched).

Not to be confused with:

- **Activation patching** — replace an activation with one from a *different* input, to establish causal role. Related toolkit, different use.
- **Fine-tuning** — modifies weights permanently.
- **Prompt engineering** — modifies inputs; different leverage point.

## How it works

**Deriving a steering vector.**

1. **Contrastive dataset.** Collect pairs of prompts $(p^+, p^-)$ that differ along the target axis (e.g. $p^+$ = sycophantic prompt, $p^- = $ neutral prompt).
2. **Record activations.** Run the model on each prompt; record the residual-stream activation at a chosen layer $\ell$ and position (often the last token).
3. **Take the mean difference.**
   $$v_\ell = \frac{1}{N} \sum_i \big( h^+_{\ell, i} - h^-_{\ell, i} \big)$$
   Alternatives: PCA on the pairwise differences; probe-based (train a linear probe on the axis, use the probe's weight vector).

**Applying the steering vector.**

At inference, modify the residual stream at layer $\ell$ at every position (or a chosen position):
$$h'_\ell = h_\ell + \alpha \cdot v_\ell$$
with scalar $\alpha$ controlling direction and strength. $\alpha > 0$ pushes toward $p^+$; $\alpha < 0$ away.

**Where to steer.** Middle layers (~0.3–0.7 depth) typically have the richest linear structure; early layers are too close to tokens; late layers are too close to logits. Sweep.

**How much to steer.** Match $\alpha \cdot \|v_\ell\|$ to roughly $\mathrm{std}(h_\ell)$ at that layer. Over-steering breaks grammar; under-steering does nothing.

## Why it matters

- **Causal interpretability.** If steering along $v$ changes behavior as predicted, $v$ is a *causal* direction, not just correlational — a much stronger claim than a probe.
- **Cheap behavior control.** No fine-tuning, no retraining. Flip a sign and the same model becomes more refusing / less sycophantic / off-topic / on-persona.
- **Jailbreak surface and defense.** Refusal is mediated by a small number of directions ([Arditi et al. 2024](https://arxiv.org/abs/2406.11717)); ablating them disables refusal. This is used both as a [weight-space-attack](../safety/weight-space-attack.md) tool and as a defense diagnostic.
- **Conditional-knowledge diagnostics.** Recent work uses steering to show that a model knows a rule but mis-judges *when* to apply it — steering suppresses over-application and exposes under-application symmetrically (Knowing-When paper, 2026).

## Gotchas & tricks

- **Asymmetric effects.** Steering "less rule-application" may suppress wrong *and* right applications. Always test both sides of a paired-case diagnostic — the Knowing-When paper flags exactly this.
- **Layer sweep is non-optional.** The best layer for one behavior is not the best for another. Start with a mid-layer sweep (every 2 layers) with small $|\alpha|$ and expand.
- **Grammar collapse.** Over-strong steering drives the residual to untrained regions and the model emits broken text. Scale back $\alpha$, or steer only at the final input token position.
- **Steering is model-specific.** A vector derived on Llama-3-8B won't steer Qwen2.5-14B; the embeddings' coordinate systems are different.
- **Linearity is approximate.** Not all behaviors have clean linear directions. If mean-difference steering fails, a learned non-linear probe might, but interpretability claims weaken.
- **Composability.** Multiple steering vectors can be added simultaneously; interactions are mostly linear at small $\alpha$ but compound non-linearly at large $\alpha$.

## Sources

- Paper: *Steering Language Models With Activation Engineering* — Turner et al., 2023 — one of the foundational demonstrations (control-vectors for GPT-2 and LLaMA).
- Paper: *Refusal in Language Models Is Mediated by a Single Direction* — Arditi et al., 2024 — the canonical single-direction result for refusal.
- Paper: *Knowing That, Knowing How, Not Knowing When: Conditional Knowledge Failures in LLM Reasoning* — 2026 — [arXiv:2612.28209](https://arxiv.org/abs/2612.28209) — careful use of steering as a diagnostic for conditional knowledge, with the paired-case caveat.
