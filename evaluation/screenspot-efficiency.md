# ScreenSpot-Efficiency (SS-E) and H-GATE
*Depth — a GUI grounding benchmark that scores agents on accuracy relative to the human time budget.*

**TL;DR:** ScreenSpot-Efficiency (SS-E) is a GUI-grounding benchmark of 9,160 real-screen-recording tasks across 36 scenarios, each annotated with per-task human expert completion times. H-GATE is the paired metric: it scores accuracy *relative to* those human reference times, so a model that takes 3× longer to be 2% more accurate is penalised. Evaluating 38 models and 87 inference configurations, the paper finds that all agents trail humans on small targets, dense interfaces, and tight time budgets — and that extended chain-of-thought reasoning or zooming usually *lower* H-GATE because the latency cost outweighs the accuracy gain.

**Prereqs:** *(none)*
**Related:** [ifeval](ifeval.md)

---

## What it is

Two artefacts:

- **SS-E dataset.** 9,160 GUI grounding tasks sampled from real screen recordings across 36 scenario types (desktop apps, mobile apps, web, specialist tools). Each task is a `(screenshot, instruction, target region)` triple with a **human expert completion time** attached.
- **H-GATE metric.** Human-Grounded Accuracy-Time Efficiency: combines accuracy and model latency against the per-task human reference time. A model "matches human efficiency" when it hits full accuracy inside the human time budget; it loses points for latency overruns or missed clicks.

## How it works

Evaluation proceeds per task:

```
1. present (screenshot, instruction) to the model
2. measure model latency t_model and predicted click location
3. compare t_model to human reference time t_h
4. score = acc * schedule(t_model / t_h)   (accuracy down-weighted when t_model >> t_h)
```

The schedule is monotonically decreasing in `t_model / t_h`, so a correct click after 3× the human time is worth less than the same click at 1×. Reported alongside raw accuracy and raw latency so the three axes are separable.

## Why it matters

- Prior GUI-grounding leaderboards (ScreenSpot, OSWorld) score accuracy only. SS-E exposes the usual fix — "think harder, zoom in, retry" — as a *regression* under realistic time budgets.
- Gives training recipes a latency-aware target signal: one can train to the H-GATE objective rather than to accuracy-only.
- The dataset is large and scenario-diverse enough to be used as a training corpus, not only an eval, which is unusual for GUI benchmarks.

## Gotchas & tricks

- Latency measurements are infrastructure-sensitive; the paper standardises on a specific inference stack. Comparing H-GATE across stacks is not meaningful.
- Human expert times vary by familiarity with the app; the benchmark reports per-scenario reference distributions, not single values.
- H-GATE penalises *speculation* and *zoom-based perception* as often as it rewards them — some strong accuracy-only models fall sharply here.
- Small-target scenarios dominate the agent–human gap; aggregate numbers can hide which scenario type is actually broken.

## Sources

- Paper: *Time to Ground: Can GUI Grounding Match Human Efficiency?* — Dang, Song, Wang et al., OpenDataLab — arXiv 2611.41659.
