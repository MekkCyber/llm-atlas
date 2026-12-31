# Adaptive Validation (Ruler-SI)
*Depth — noise-calibrated, budget-aware validation for self-improving LLM / agent systems.*

**TL;DR:** Self-improvement loops accept or reject candidate updates based on a short validation run. Fixed budgets and fixed thresholds ignore that evaluation noise varies across models and benchmarks, so "wins" can be artifacts. Ruler-SI is a plug-in validation loop that spends more samples where the score margin is unclear and stops early where it is — with a learned gate that reads current means, variances, and confidence intervals to decide stop-vs-continue. Reports 35% fewer evaluation tokens with test gains comparable to native validation across four optimizers and four benchmarks.

**Prereqs:** [README.md](README.md), [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md)
**Related:** [neyman-allocation.md](neyman-allocation.md) · [../post-training/rl-prompt-curation.md](../post-training/rl-prompt-curation.md)

---

## What it is

A drop-in replacement for the "evaluate the candidate on N samples" step inside any self-improvement loop (prompt-optimization agents, RL-with-self-play loops, automated reward-model training). Instead of a fixed $N$, Ruler-SI runs a sequential sampling procedure driven by the observed signal-to-noise on the fly.

## How it works

Given a candidate update $c$ and a baseline $b$, the loop maintains running estimates of mean score, score variance, and a confidence interval for the difference $\mu_c - \mu_b$:

1. **Sample a mini-batch.** Draw $m$ evaluation prompts, score both $c$ and $b$, update the estimates.
2. **Gate decision.** A learned gate reads $(\hat\mu_c, \hat\mu_b, \hat\sigma_c, \hat\sigma_b, \text{CI margin}, \text{samples-so-far})$ and emits one of: *accept*, *reject*, *continue*. If accept or reject, stop. If continue, go to step 1.
3. **Budget cap.** A hard ceiling on total samples prevents runaway. If the cap is hit without a confident decision, fall back to a noise-aware acceptance rule (accept if the lower bound of $\mu_c - \mu_b > 0$).

The "noise-calibrated" part is critical: the gate isn't thresholding raw score differences, it's thresholding differences *scaled by observed variance*. A 1-point lead on a noisy benchmark may not clear the bar; a 0.3-point lead on a sharp one may.

## Why it matters

- **Self-improvement spends surprising compute on evaluation, not optimization.** Cutting eval tokens by 35% is a straight compute win, with no change to the optimizer.
- **Names a field-wide failure mode.** Noise-blind acceptance ("accept if new score ≥ old") is a common source of ghost improvements in prompt-optimization papers. Adaptive, noise-aware acceptance is the fix.
- **Plug-in.** Works around whatever optimizer is deciding candidates — the validation API stays the same.
- **Transferable across benchmarks and backbones.** The gate takes normalized features (CI margin, variance ratio), so it generalizes between tasks with different absolute score scales.

## Gotchas & tricks

- **Gate needs training data.** The learned gate is trained on labeled trajectories of (observed stats → correct decision). Collect this once per task family; the gate transfers within families but may drift across (e.g. coding benchmarks → math benchmarks).
- **Early-stop can bias toward rejection.** Candidates that start noisy and converge slowly can be rejected before their true mean emerges. Tune the gate's cost asymmetry: false-reject is a *missed* improvement, false-accept is a *degraded* model.
- **Variance estimates are themselves noisy.** On very short budgets, $\hat\sigma$ can be off by a factor. Use Welford's online algorithm and a small prior or Bayesian shrinkage.
- **Not a replacement for benchmark decontamination.** Noise-aware validation still trusts the benchmark; a contaminated eval stays contaminated. Pair with [../data/decontamination.md](../data/decontamination.md).
- **Different from rejection sampling.** Rejection sampling picks among candidate outputs for a *single* model; adaptive validation picks among candidate *models/configurations* by noise-aware comparison.

## Sources

- Paper: *Ruler-SI: Noise-Calibrated Adaptive Validation for Agent Self-Improvement* — Li et al., 2026 — arXiv [2612.43788](https://arxiv.org/abs/2612.43788).
