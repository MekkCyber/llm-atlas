# Contrastive Covariance Filtering (CCF)
*Depth — post-hoc projector that undoes LoRA fine-tuning drift without retraining.*

**TL;DR:** LoRA fine-tuning adapts a base model to a target domain but often degrades general-reasoning performance. CCF treats the drift as a shift in activation covariance and filters the LoRA delta by projecting it onto a subspace defined by the contrast between pre- and post-fine-tune covariances. Closed-form, no retraining, applied once per checkpoint.

**Prereqs:** [post-training/fine-tuning/README](README.md)
**Related:** (no LoRA depth file yet)

---

## What it is

A post-hoc repair for LoRA / low-rank adapters that preserves domain-fine-tuned behavior while recovering most of the lost general-capability performance. The paper arrives at CCF by observing that autonomous weight-editing agents on 4B–27B LLMs converge, across many independent runs, on this same closed-form recipe.

## How it works

Given a base model `W` and LoRA delta `ΔW = BA`, and activation covariance matrices `Σ_pre` (base model on a general-domain probe set) and `Σ_post` (fine-tuned model on the same probe set):

1. Compute the covariance contrast `C = Σ_post - Σ_pre` (per layer, per activation site).
2. Eigendecompose `C`; the top eigenvectors span the directions along which fine-tuning amplified activations most (candidate drift directions).
3. Build a projector `P` that removes the drift subspace while preserving the LoRA delta's component in the task-aligned subspace.
4. Replace `ΔW` with `P · ΔW`. Merge into `W` or keep as adapter.

No gradient steps, no held-out loss, just linear algebra on activation statistics.

## Why it matters

A free preservation trick for the common LoRA problem. On 4B–27B models for CAD code generation plus math and safety domains, CCF keeps most of the LoRA target-task gains while restoring most of the lost general reasoning. The second contribution — that weight-editing agents converge on CCF rather than learning new skills — is a crisp capability claim: weight editing is a repair tool, not a learning algorithm.

## Gotchas & tricks

- **Probe set choice** dominates results: the probe must represent the general-capability distribution you want to preserve, not the fine-tune target.
- **Rank of the filter.** Removing too many drift directions kills the LoRA gain; too few leaves drift. Paper gives per-model defaults.
- **Scope.** Works for drift that is primarily a shift in covariance; catastrophic forgetting that collapses specific skills along orthogonal directions is partially addressed, not fully.
- **Repair ≠ learning.** CCF cannot teach a model new facts or skills, it can only recover what was already there. Use SFT/RL for acquisition.

## Sources

- Paper: *From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift* — Massoudi, Corecco, Duthé, Fuge — ETH Zurich — 2026 — [arXiv:2612.31817](https://arxiv.org/abs/2612.31817)
