# CalibFlow
*Depth — self-calibrated spectral flow for training-free model merging.*

**TL;DR:** Linear / task-arithmetic merging combines $N$ fine-tuned models with one scalar per model, hand-tuned. CalibFlow (Ant Group, 2026) instead decomposes each fine-tune's delta in the singular-value (spectral) domain and uses the deltas' own singular statistics to decide, *per spectral direction*, how much of each ingredient to keep. Training-free, no hyperparameters tuned per merge. Beats TIES / DARE / linear-average baselines on the merging benchmarks reported.

**Prereqs:** [../pre-training/model-souping.md](../pre-training/model-souping.md), [fine-tuning/README](fine-tuning/README.md)
**Related:** [_post-training](_post-training.md), [_rewards](_rewards.md)

---

## What it is

Model merging combines $N$ fine-tuned models $\{\theta_i\}_{i=1}^N$ sharing a parent $\theta_0$ into one merged model $\theta^*$. The standard approaches work on the *deltas* $\Delta_i = \theta_i - \theta_0$:

- **Linear average / souping**: $\theta^* = \theta_0 + \frac{1}{N} \sum_i \Delta_i$.
- **Task arithmetic**: $\theta^* = \theta_0 + \sum_i w_i \Delta_i$, with $w_i$ hand-tuned.
- **TIES / DARE**: sparsify and sign-align deltas before summing.

All of them combine deltas in the *raw weight space*. CalibFlow instead works in the **spectral (SVD) space of each $\Delta_i$**, treating each singular direction independently and using the deltas' own spectrum to self-calibrate the mixing weights.

## How it works

### Per-matrix spectral decomposition

For each parameter matrix $W$ (per layer, per linear block) and each ingredient $i$, compute the SVD of $\Delta_i^{(W)}$:

$$
\Delta_i^{(W)} = U_i \Sigma_i V_i^\top
$$

The singular values $\Sigma_i$ rank how much each ingredient contributes along each left/right-singular direction.

### Self-calibrated spectral flow

Rather than pick scalar $w_i$'s, CalibFlow forms the merged delta $\Delta^{*(W)}$ by a flow in spectral space between the ingredients' singular directions, with per-direction weights computed from the ingredients' *own* singular statistics:

1. For each direction $k$, the mixing weight $\alpha_{i,k}$ is a function of $\sigma_{i,k}$ (the $i$-th ingredient's $k$-th singular value) relative to the others. Directions where one ingredient strongly dominates get its contribution; directions where multiple ingredients agree are mixed.
2. The flow is computed in closed form from the SVDs — no optimization loop, no held-out validation set.
3. The merged delta reconstructs as a weighted spectral sum; adding $\theta_0$ gives the merged model.

The self-calibration is the novelty: existing training-free methods either pick one scalar per ingredient (coarse) or require a held-out set to tune (not training-free in spirit). CalibFlow replaces both with direction-wise statistics of the ingredients.

### No hyperparameters

The paper's "training-free" is literal: no held-out eval to pick $w_i$, no retraining, no fit. The one knob is which directions count as "aligned enough" to merge vs "dominant enough to keep" — the paper sets this from spectrum statistics, not by tuning.

## Why it matters

- **Restores the "free" in training-free merging.** Task-arithmetic and TIES both required per-ingredient hyperparameter sweeps on a held-out set. CalibFlow removes that.
- **Beats the baselines on reported benchmarks.** Direction-wise mixing exploits structure that scalar-weighted mixing can't, so the quality bump is both expected and empirically confirmed.
- **Composes with other merging tricks.** CalibFlow replaces the scalar-combination step; sparsification (TIES / DARE) can still be applied to the deltas before spectral decomposition.

## Gotchas & tricks

- **SVD cost.** Per-matrix SVD is $O(d^3)$ for a $d \times d$ matrix. For large models this is expensive but one-shot; truncated SVD (keep top-$k$ singular values) is a reasonable speed-up with negligible quality loss when the rank of fine-tuning deltas is small (often true).
- **Shared parent required.** Like souping, spectral merging assumes the $\Delta_i$'s are measured against the same $\theta_0$. Merging across different base models needs separate alignment first.
- **Not for weight-tied layers.** Embeddings and LM heads are often weight-tied — be careful to merge the shared tensor once, not once per use.
- **Interaction with LoRA.** LoRA adapters are already low-rank — the spectral decomposition becomes trivial and CalibFlow's flow reduces toward task-arithmetic. CalibFlow's edge is clearest for full fine-tunes.
- **Doesn't help if deltas are orthogonal or redundant.** If $\{\Delta_i\}$ are orthogonal (different subspaces), scalar sums already work fine. If they're redundant (same direction), no method helps.

## Sources

- Paper: *CalibFlow: Self-Calibrated Spectral Flow for Training-Free Model Merging* — Hong, Peng, Zhou, Chen, Lan, Zhu, Wang, Zhang, Ant Group / Renmin U / SJTU, 2026 — [arXiv 2612.38977](https://arxiv.org/abs/2612.38977).
- Related: *Model soups* — Wortsman et al., 2022.
- Related: *Editing Models with Task Arithmetic* — Ilharco et al., 2023.
- Related: *TIES-Merging* — Yadav et al., 2023.
- Related: *DARE* — Yu et al., 2023.
