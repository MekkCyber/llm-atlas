# Principle Retention (RGSP)
*Depth — gradient projection + NLL retention to stop principle forgetting in recursive self-play.*

**TL;DR:** Recursive self-play reliably improves task accuracy but silently degrades the model's adherence to constraints it followed before — safety filters, format rules, tool-use discipline. Retention-Guided Self-Play (RGSP) fixes this by (1) keeping a reference task bank that encodes the principles, (2) projecting gradient updates against reference gradients to avoid directions that hurt them, and (3) adding a negative-log-likelihood retention term over the reference bank.

**Prereqs:** [recursive-self-play](recursive-self-play.md), [_rl](_rl.md)
**Related:** [alignment-faking](../safety/alignment-faking.md), [principle-retention](principle-retention.md)

---

## What it is

A training-side regularizer for self-play. "Principles" are concrete behaviors — refusing certain prompts, emitting required format tokens, calling tools correctly, following a reasoning spec — captured as a *reference task bank* $\mathcal{D}_\text{ref}$ with known-good target responses.

RGSP wraps the standard self-play update with two retention mechanisms:

- **Gradient projection.** Compute the self-play gradient $g_{SP}$ and the reference gradient $g_\text{ref}$. If $\langle g_{SP}, g_\text{ref} \rangle < 0$, project $g_{SP}$ onto the subspace orthogonal to $g_\text{ref}$ before applying it. (Variant of gradient-episodic-memory from continual learning.)
- **NLL retention term.** Add $\lambda \cdot \text{NLL}(y^\text{ref} \mid x^\text{ref})$ to the loss, where $(x^\text{ref}, y^\text{ref}) \in \mathcal{D}_\text{ref}$. Keeps the model close to the reference distribution on those inputs.

## How it works

Per training step:

1. Sample a self-play batch $B_\text{SP}$ (task, model solution, reward) and compute $g_\text{SP}$.
2. Sample a reference batch $B_\text{ref}$ from $\mathcal{D}_\text{ref}$ and compute $g_\text{ref}$ from the NLL retention loss.
3. If $\langle g_\text{SP}, g_\text{ref} \rangle < 0$: project $g_\text{SP} \leftarrow g_\text{SP} - \frac{\langle g_\text{SP}, g_\text{ref} \rangle}{\|g_\text{ref}\|^2} g_\text{ref}$.
4. Final update: $\theta \leftarrow \theta - \eta (g_\text{SP} + \lambda g_\text{ref})$.

The reference bank is small (hundreds to low thousands of examples) — enough to span the principles without dominating training.

## Why it matters

As self-play becomes the default post-training paradigm, silent drift from the original behavior specification is a *safety* issue, not just a capability one. A model that improves on MATH while losing its refusal training is a material regression.

Reported results (Qwen, Gemma backbones): RGSP beats vanilla Skill Self-Play on **API-Bank** (tool-use principles), **ZebraLogic**, **MATH**, **DeepMath** — on both task accuracy *and* principle adherence. The two aren't in tension; the regularizer improves both because it narrows the update direction to high-signal subspace.

## Gotchas & tricks

- **Reference bank coverage matters more than size.** A few hundred well-chosen examples per principle beats tens of thousands of similar ones. Diversify across prompt styles and difficulties.
- **Projection vs. NLL penalty trade.** Projection alone can zero out useful updates on hard cases; NLL alone slows learning. Use both.
- **Compute overhead.** Reference-batch forward+backward adds ~30–50% per step. Amortize by computing $g_\text{ref}$ every K steps and keeping a running estimate.
- **Principle can be captured, not just preserved.** If a reference example is wrong (a sloppy rubric), RGSP will lock the model to the wrong behavior. Audit the reference bank the way you'd audit a safety eval.
- **Interaction with other regularizers.** KL to the reference policy (common in PPO) and RGSP's NLL term overlap. Don't stack both at full weight.

## Sources

- Paper: *Preserving Task Principles in Recursive Self-Play* — Yu et al., 2026 — arXiv:2612.14114.
- Prior art: *Gradient Episodic Memory* (Lopez-Paz & Ranzato, 2017) — continual-learning root of the projection idea.
