# Multi-Model Neyman Allocation (MMNA)
*Depth — IRT-informed adaptive sample allocation for variance-reduced LLM benchmark evaluation.*

**TL;DR:** Evaluating an LLM by uniform sampling across benchmark items wastes compute on low-variance items. Per-item Neyman allocation samples proportionally to item standard deviation, but needs a variance estimate it doesn't have on cold starts. MMNA plugs an Item Response Theory (IRT) model into the loop to borrow strength across items and models, producing sharper variance estimates. Reports ~10% MSE reduction vs the best baseline and ~20% vs uniform, in both warm- and cold-start settings, at a budget of 88 samples per item.

**Prereqs:** [README.md](README.md), [mmlu.md](mmlu.md)
**Related:** [adaptive-validation.md](adaptive-validation.md)

---

## What it is

A three-stage estimator for an aggregate model score across a large benchmark. Where the baseline procedure samples each item uniformly and averages, MMNA treats sample allocation as an optimal-design problem: spend more samples on items whose per-item score has high variance (so the aggregate MSE is dominated by them), fewer on items where the variance is already low.

## How it works

Classic Neyman allocation for a stratified estimator says: optimal sample size for stratum $i$ is

$$
n_i^* \propto \sigma_i / \sqrt{c_i}
$$

where $\sigma_i$ is the per-item score standard deviation and $c_i$ the per-sample cost. The practical problem: on item $i$ you don't know $\sigma_i$ before sampling.

MMNA's three stages:

1. **Pilot pass.** Small uniform sample per item to seed per-item variance estimates.
2. **IRT joint model.** Fit an Item Response Theory model over (model, item, score) jointly. IRT shares information: item difficulty is estimated across all models; model ability is estimated across all items. The joint fit produces sharper per-item variance estimates than empirical noise alone, especially for cold starts where no prior data exists.
3. **Allocate and finish.** Use the IRT-informed $\hat\sigma_i$ in Neyman allocation. A dynamic weighting step reduces within-item weight imbalance while keeping the aggregate estimator unbiased.

The final aggregate is a reweighted average that compensates for the non-uniform sampling.

## Why it matters

- **Evaluation is now a serious compute line.** Frontier LLMs are evaluated on dozens of benchmark suites; 20% fewer samples per item at the same MSE compounds quickly.
- **Unbiased.** Unlike heuristic "skip easy items" strategies, MMNA's dynamic weights keep the estimator unbiased — the aggregate score has the same expectation as the uniform-sample estimator.
- **IRT structure is reusable.** The IRT model fit once on a given benchmark can inform future evaluations on new models — a cold start under MMNA is still better than a cold start under uniform.
- **Direct lever on model-comparison pipelines.** Lower MSE at fixed budget means tighter confidence intervals on head-to-head comparisons.

## Gotchas & tricks

- **IRT fit needs a model matrix.** You need scores on multiple models (even synthetic / lightweight ones) to fit IRT. If you're evaluating a single new model from scratch, use publicly reported scores of reference models to seed IRT.
- **"88 samples per item" is a reporting detail.** The MSE comparisons are at that specific budget; the shape of the curve matters more. Try your own target budget and run the same comparisons.
- **Breaks on near-constant items.** Items where all models score the same (easy or impossible) have $\sigma_i \approx 0$ and get effectively no samples. That's correct, but worth checking: if every model is at ceiling, you're measuring nothing.
- **Dynamic weighting must be monitored.** The within-item weight-balance step uses historical allocation to avoid large weight swings. Log the weights per round to catch pathological trajectories.
- **Different from [adaptive-validation.md](adaptive-validation.md).** Ruler-SI decides *when to stop* comparing two models; MMNA decides *how to spend a fixed budget* across items. The two are complementary.

## Sources

- Paper: *Variance Reduction in LLM Evaluation via Unbiased Adaptive Allocation* — Li, 2026 — arXiv [2612.43785](https://arxiv.org/abs/2612.43785).
