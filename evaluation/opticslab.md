# OpticsLab
*Depth — a simulated-optics agent benchmark that grades uncertainty calibration alongside correctness.*

**TL;DR:** 20 tabletop-optics experiments (lenses, polarizers, interferometers) simulated with *realistic instrument imperfections*. LLM agents run the lab and are graded on **both** physical accuracy **and** whether their reported error bars cover the true value. Across 18 frontier models, the best passes only ~50% of tasks; the main failure mode is overconfident error bars.

**Prereqs:** [README](./README.md)
**Related:** [livecodebench](./livecodebench.md)

---

## What it is

A **scientific-agent** benchmark where "success" requires producing both a right answer *and* calibrated uncertainty about it. In real experiments, saying "measured 1.52 ± 0.01" and being wrong is worse than saying "1.52 ± 0.30" and being right; OpticsLab bakes that in.

## How it works

- **20 experiments** cover classical optics topics (refraction, interference, polarization, diffraction). Each is implemented in a simulator that injects systematic error (miscalibrated instruments, ambient noise, drift) so a well-run experiment must account for it.
- **Interactive agent interface.** The agent chooses instruments, takes measurements, inspects raw data, and reports a final value **with an uncertainty interval**.
- **Grading function.** A task passes only if:
  1. The reported value is within physical tolerance of the true value, **and**
  2. The reported uncertainty interval **covers** the true value.
- **18 models** evaluated spanning open and closed frontier.

### Headline numbers

- Best model: ~**50% task pass rate**.
- Dominant failure: reported intervals are too **tight**, so a nominally correct measurement fails because the error bar excludes the truth.

## Why it matters

- First serious LLM-agent benchmark that treats **calibrated uncertainty** as a first-class capability, not a post-hoc evaluation metric.
- Likely to become the template for scientific agent evals — any domain with measurement will inherit this grading pattern.
- Exposes a capability gap that pure "correctness-only" scoreboards hide: models with ~95% correctness can still have ~30% uncertainty-cover rate, which kills them for real science.

## Gotchas & tricks

- The simulator is faithful to classical optics but is *not* a real lab — agents can't be evaluated on genuinely novel physics here.
- Uncertainty reporting is sensitive to prompt format; the paper controls for this by standardizing the interface.
- Weak models can score 0% on calibration before they score 0% on correctness — the grading is multiplicative, not additive.

## Sources

- Paper: *OpticsLab: Can LLM Agents Run Laboratory Experiments?* — Gao et al. (BAAI, Renmin, Kansas State), 2026 — [arXiv:2612.13082](https://arxiv.org/abs/2612.13082)
