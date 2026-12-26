# CalibFlow (Self-Calibrated Spectral Flow Merging)

*Depth — a training-free merger for specialist models that calibrates per-direction mixing against prompt activations.*

**TL;DR:** [Model souping](model-souping.md) averages specialist weights uniformly. CalibFlow instead uses **specialist activations on calibration prompts** to decide which weight-space directions each specialist should drive, flows along those directions with **width-normalized finite-time spectral smoothing** to limit drift in weakly constrained directions, and runs a **restarted second pass** that re-weights specialists by how much they regressed on their calibration pilots. Across four pretrained bases (two architecture families) and merges of 4–16 specialists, it beats baselines on both specialist absorption and general-capability retention **without task-specific hyperparameter retuning**.

**Prereqs:** [model-souping](model-souping.md), [transformer-block](../architectures/transformer-block.md)
**Related:** [_lr-schedules](_lr-schedules.md), [fine-tuning/README](../post-training/fine-tuning/README.md)

---

## What it is

A training-free weight-merging method that extends uniform / greedy souping with two ideas:

1. **Activation-calibrated direction weighting.** Combine a weight-space proxy (the specialist's delta from the base) with the specialist's prompt activations to tell which directions are load-bearing for which specialist. Mixing is per-direction, alignment-adaptive.
2. **Spectral-flow smoothing with restarts.** Rather than averaging weights, flow from the base along the specialist-aligned directions for a finite time; width-normalize to limit drift along weakly constrained directions. A second pass restarts with specialists re-weighted by their relative pilot error from the first pass.

The pretrained base model can optionally act as a **zero-target boundary** on unlabeled general prompts — i.e., directions the base prefers to keep are stabilized against drift.

---

## How it works

### Direction weighting

Each specialist $i$ has a weight delta $\Delta_i = \theta_i - \theta_0$ and a set of activations $A_i$ on its calibration prompts. CalibFlow uses both:

- **Weight proxy:** singular directions of $\Delta_i$ identify where specialist $i$ moved from the base.
- **Activation proxy:** $A_i$ identifies which of those directions are actually exercised on real inputs.

A direction counts toward specialist $i$'s mix only when both agree, so purely cosmetic weight changes with no activation support don't shape the merge.

### Width-normalized spectral flow

Mixing is not "take $\alpha \Delta_i$." It's a *flow*:

- Treat merging as a finite-time ODE from $\theta_0$ along the weighted specialist directions.
- Normalize by width so narrow directions (low-rank, high per-parameter cost) don't dominate.

This is where the "spectral" in the name lives: the mixing lives in the SVD basis of the stacked $\Delta$'s, with width-normalized flow rates.

### Restart with error reweighting

After one flow pass, score each specialist against its own pilot prompts. Specialists with higher pilot error get **more weight** in a second restarted pass — not less. The intuition: pilot error says the first pass under-served that specialist, so correct by concentrating more flow along its direction next time.

### General-capability guardrail

If the base's own prompts are available, include them as a **zero-target boundary domain** — the flow is pulled back toward the base in directions those prompts occupy. This is what keeps general capability intact.

### Headline numbers

- **Four pretrained bases, two architecture families.**
- **Merges of 4 to 16 specialists.**
- Better **specialist absorption AND general-capability retention** than competitive baselines (task-arithmetic and TIES-family methods), **without task-specific hyperparameter retuning**.

## Why it matters

- **Model merging is the production default for release-time consolidation.** Llama 3, OLMo 2, Kimi k1.5's long2short all rely on it. A sharper merger drops directly into those pipelines.
- **Zero training.** Important when you have specialist checkpoints but no compute budget for a joint SFT pass.
- **No per-task tuning.** Compared to task-arithmetic's $\alpha$ sweep, CalibFlow's hyperparameters are shared across tasks, so the engineering cost does not scale with the number of specialists merged.

## Gotchas & tricks

- **Calibration prompts have to actually exercise the specialist.** A specialist for code needs code prompts; general prompts won't surface its load-bearing directions.
- **Activation proxy is cheap but not free.** You need one forward pass per calibration prompt per specialist; budget this when merging 16 specialists.
- **Restart heuristic can overcorrect.** A specialist with high pilot error because its training was bad (not because the first pass under-served it) gets upweighted; rare in practice but worth monitoring.
- **General-capability guardrail needs unlabeled general prompts.** If you don't have them, skip the zero-target boundary and accept somewhat more drift.
- **Not a cure for cross-init averaging.** Like plain [souping](model-souping.md), CalibFlow assumes specialists share an initialization (or a near one). It is not a replacement for Git Re-Basin-style permutation alignment.

## Sources

- Paper: *CalibFlow: Self-Calibrated Spectral Flow for Training-Free Model Merging* — Hong, Peng, Zhou, Chen, Lan, Zhu, Wang, Zhang, Ant Group / RUC / SJTU, 2026, [arXiv 2612.38977](https://arxiv.org/abs/2612.38977).
- Paper (predecessor): *Model Soups* — Wortsman et al., 2022.
