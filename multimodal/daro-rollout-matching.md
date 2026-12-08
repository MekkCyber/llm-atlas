# DaRo — Data-Aligned Rollout Distribution Matching

*Depth — diffusion post-training that matches per-step rollout states to the noised target-data distribution, with no teacher scores and no reward model.*

**TL;DR:** DaRo post-trains a diffusion model using only *target images* — no teacher scores, no learned reward. At each sampling step, it matches the distribution of rollout states to the distribution of noised target images, measured by **energy distance on features from a frozen visual encoder**. Updates are **local**: only the step that produced each state is updated, so there's no backprop through the full rollout. Improves both image quality and sample diversity over teacher-score and reward-based baselines on Qwen-Image, Z-Image, and HunyuanImage-3.0.

**Prereqs:** [../post-training/_post-training.md](../post-training/_post-training.md)
**Related:** [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md), [../data/_data-curation.md](../data/_data-curation.md)

---

## What it is

A teacher-free, reward-free post-training objective for diffusion models. Given a pretrained diffusion model and a set of *target images* (the data distribution you want it to produce better), DaRo nudges per-step rollout states toward the noised target distribution at the matching noise level, in a frozen-encoder feature space.

## How it works

Sampling a diffusion rollout produces a sequence of intermediate states $x_T, x_{T-1}, \ldots, x_0$. For each step $t$:

1. **Noise target data** to the same noise level $t$ to get $\tilde x^{\text{data}}_t$.
2. **Embed** both the rollout state $x_t$ and $\tilde x^{\text{data}}_t$ through a frozen visual encoder $\phi$.
3. **Distribution distance.** Compute the **energy distance** between the batches of $\phi(x_t)$ and $\phi(\tilde x^{\text{data}}_t)$. Energy distance is a sample-based, kernel-free discrepancy that's smooth and cheap.
4. **Local update.** Backprop the distance only through the diffusion step that *produced* $x_t$ — not through the entire rollout. This avoids the memory blow-up and bias of full-rollout differentiation.

Repeat across steps and batches. No reward model is trained; no teacher scores are queried.

## Why it matters

- **Removes two crutches at once.** Teacher-based post-training is biased toward the teacher's artifacts; reward-based post-training needs a trained reward model with its own biases. DaRo removes both: the "teacher" is the data itself.
- **Local updates are the key trick.** Backprop through full diffusion rollouts is expensive and gradient-pathological. DaRo's per-step update preserves the distribution-matching signal while keeping memory and gradient variance in check.
- **Works across model families.** Reported gains hold on Qwen-Image, Z-Image, and HunyuanImage-3.0 — not one architecture's quirk.
- **Diversity-friendly.** Teacher distillation and reward RL both compress the output distribution (mode-seeking). Distribution matching, by construction, preserves variance.

## Gotchas & tricks

- **Choice of $\phi$ matters.** The frozen encoder decides which features are "aligned." A CLIP-style encoder biases toward semantic alignment; a DINO-style encoder biases toward geometric alignment. Pick for the target axis.
- **Energy distance needs batch size.** Sample-based discrepancies are noisy at small batch; DaRo relies on batches big enough to estimate the two distributions.
- **Local update is lossy but necessary.** Ignoring the chain-rule contribution from downstream steps is a bias, but experiments show the trade is worth it. A true full-rollout objective doesn't fit in memory at serving-sized resolutions.
- **Not a fine-tune replacement.** If the base model is miscalibrated, DaRo won't repair it — it refines an already-aligned distribution.
- **Step schedule matters.** Updating a uniform set of steps vs. concentrating on mid-noise steps changes both speed and quality. Mid-noise emphasis is usually a sweet spot.

## Sources

- Paper: *The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions* — Jiang, Po, Hao, Sun, Xu, Gong, Wang, Chen, Tencent, 2026 — [arXiv 2612.05783](https://arxiv.org/abs/2612.05783).
- Related: *Energy Statistics* — Székely & Rizzo — the mathematical basis for the energy-distance discrepancy.
- Context: *DPO* and *RLHF for images* — the reward-based baselines DaRo outperforms.
