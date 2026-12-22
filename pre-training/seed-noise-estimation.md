# Seed Noise Estimation
*Depth — how to estimate the variance of small-scale pretraining runs so recipe rankings transfer to large scale.*

**TL;DR:** Small-scale pretraining experiments guide billion-parameter recipe decisions. Most reported numbers are single-seed and use cheap proxies for cross-seed variance. A 2026 analysis shows three common proxies fail: (1) **checkpoint spread** inside one run is biased and the bias flips sign between accuracy and log-perplexity, (2) **single-source seed variation** leaves total variance unidentified — bundled or crossed seed designs with recipe-specific variance estimates are required, (3) a target-free **separability ratio** tracks pairwise transfer to large scale but high-separability rankings can still fail under scale shift. The paper's prescription: bundle/cross seeds, per-recipe variance, separability as a diagnostic (not a guarantee).

**Prereqs:** [README](README.md)
**Related:** [model-souping](model-souping.md), [../evaluation/README](../evaluation/README.md), [_lr-schedules](_lr-schedules.md)

---

## What it is

A measurement methodology for proxy pretraining experiments — the small runs (hundreds of millions of parameters, tens of billions of tokens) used to decide architecture, data mix, optimizer or LR-schedule choices for a frontier run.

The single question at the center: how much of a measured gap between two recipes at small scale is signal (the recipe actually matters) vs. noise (one seed got lucky), and how does the answer transfer to bigger scale?

## How it works

### Three shortcuts, three failures

**1. Checkpoint spread within one run.** Common shortcut: treat the variance of evaluations across nearby checkpoints as a proxy for across-seed variance. The paper shows this is **biased**, and the sign of the bias **flips** between discrete accuracy and log-perplexity — so you cannot pick a direction to be safe on. Use it only as a sanity-floor, not as a replacement for multiple seeds.

**2. Single-source seed variation.** Running with only one seed source (data order, or init, or dropout) and estimating variance from the resulting spread **leaves total variance unidentified**. Different sources contribute differently and their contributions depend on the recipe. The paper recommends **bundled** (all sources varied together) or **crossed** (factorial over sources) designs, with variance estimates specific to each recipe.

**3. Separability ratio.** A target-free proxy: the ratio of between-recipe differences to within-recipe variance. Higher separability predicts better transfer under scale. The paper shows this **tracks** pairwise transfer but **does not guarantee** it — high-separability rankings can still flip under scale shift. Use as a diagnostic (reject rankings with low separability) rather than as a certificate.

### What a credible small-scale ranking report looks like

- Multiple seeds per recipe, with variance estimated under a bundled or crossed design.
- Variance estimate **per recipe** — do not borrow one recipe's variance to interpret another's.
- Separability reported alongside point estimates.
- A statement about which decision thresholds the ranking supports (e.g., "A beats B under separability > 1.5 at this scale; extrapolate with care").

## Why it matters

- **Scaling-law practice depends on this.** Every frontier run is seeded by a small-scale proxy study; if the proxy's noise is misestimated, the frontier decision follows noise.
- **Published practices need revisiting.** The checkpoint-spread shortcut is widespread; the sign-flipping bias is a direct caution against it.
- **Reproducibility compound.** Treating each small-scale number as a point estimate with no variance disclosure obscures whether later groups will see the same ranking; bundled-design variance reporting is a cheap step toward reproducibility.

## Gotchas & tricks

- **Discrete-metric variance is different from continuous-metric variance.** Accuracy jumps in discrete steps as predictions flip; log-perplexity moves smoothly. Shortcuts that are biased in opposite directions on these can look consistent if you only check one.
- **Larger models aren't automatically less noisy.** Scale shift can increase or decrease seed variance depending on the regime; do not assume your small-scale noise envelope transfers.
- **Crossed designs are more informative per-seed.** If seeds are expensive, prefer a crossed design (fewer seeds total, each varying multiple sources) over many single-source seeds.
- **Separability can be gamed.** Shrinking the within-recipe variance (more seeds, tighter LR) raises separability without changing the mean; report both the numerator and the denominator.
- **This is not a scaling-law paper.** The scaling-law literature focuses on mean trends under scale; this complements it by asking what the *noise* around those means does to recipe rankings.

## Sources

- Paper: *Accounting for Seed Noise in Language Model Pretraining: From Checkpoint Spread to Proxy Recipe Rankings* — anon., 2026 — [arXiv:2612.30317](https://arxiv.org/abs/2612.30317). The three negative results on shortcuts, the bundled/crossed-seed prescription, and the separability-ratio diagnostic.
