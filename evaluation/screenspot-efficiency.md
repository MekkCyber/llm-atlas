# ScreenSpot-Efficiency (SS-E) + H-GATE

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A GUI-grounding benchmark whose central contribution is **measuring latency alongside accuracy**. 9,160 tasks drawn from real screen recordings, each annotated with **human-expert completion time**. The companion metric **H-GATE** scores an agent against the per-task human reference, jointly weighing correctness and speed. Finding: current agents approach human efficiency on simple targets but fall far behind on small elements, complex interfaces, and tight time budgets — and **extended reasoning or iterative zoom hurts H-GATE** more than it helps.

**Prereqs:** [livecodebench](livecodebench.md) (benchmark-protocol reference)
**Related:** [aime](aime.md), [humaneval](humaneval.md)

---

## What it is

Prior GUI-grounding benchmarks (ScreenSpot, VisualWebArena, Mind2Web) report whether a model's predicted click lands on the correct element. They say nothing about **how long** the model took, which is the metric that matters when a human waits for a real action to happen.

SS-E adds the missing axis: **efficiency**. Every task carries a human-expert reference time; H-GATE measures agents against that reference.

## How it works

### Dataset

- **9,160 GUI grounding tasks** sourced from real screen recordings (not synthetic layouts).
- **Human-expert completion time** per task, collected by recording annotators performing the task.
- Tasks span desktop, web, and mobile UIs; target sizes range from tiny icons to large buttons.

### H-GATE metric

H-GATE scores a model's output against the human reference along two dimensions:

$$
\text{H-GATE} = \text{accuracy} \cdot f(\text{agent\_time} \,/\, \text{human\_time})
$$

where $f$ is a monotone-decreasing function that saturates when the agent matches human speed and decays as the agent gets slower. Exact form documented in the paper.

The result: a model that is 100% accurate but 10× slower than a human gets a worse H-GATE than one that is 95% accurate at human speed.

### Evaluation sweep

The paper evaluates **38 models across 87 inference configurations** (different reasoning lengths, zoom strategies, chain-of-thought depths). This produces the first cross-cut of how inference-time techniques trade accuracy for latency on GUI tasks.

## Why it matters

- **Latency is a first-class metric for CUAs.** H-GATE is the first widely-usable score that captures the real user experience.
- **Challenges the "more reasoning = better" default.** Extended CoT and iterative zoom-in strategies generally *lose* under H-GATE — their accuracy gains don't repay their latency costs. Changes how practitioners choose inference budgets.
- **Difficulty axes exposed.** Agents approach human efficiency on simple targets but fall well behind on:
  - **Small elements** — tiny icons, dense toolbars.
  - **Visually complex interfaces** — crowded layouts, overlapping windows.
  - **Tight response-time requirements** — any task with a <1s budget.
- **Open-sourced.** The benchmark and human-time annotations are released, so any new CUA can be scored against the same reference.

## Gotchas & tricks

- **Human time is per-task, not averaged.** Easy tasks have tight references; hard tasks have loose ones. An agent that is uniformly 2× slower loses more on easy tasks than on hard ones — which matches user experience.
- **Model latency measurement.** H-GATE measures end-to-end latency including tokenization, prefill, and all reasoning steps. Hardware is standardized in the paper; third-party evaluations should disclose their setup.
- **Not a training signal.** H-GATE is a metric, not a loss; latency penalties in training are a separate open problem.
- **Doesn't cover multi-step tasks.** SS-E is single-click grounding; multi-step CUA benchmarks (OSWorld, WebArena) still complement it.

## Sources

- Paper: *Time to Ground: Can GUI Grounding Match Human Efficiency?* — Chenhao Dang, Jiahe Song, Tonghan Wang et al. (OpenDataLab), 2026 — [arXiv:2611.41659](https://arxiv.org/abs/2611.41659).
- Dataset: SS-E release (9,160 tasks with human-time annotations).
- Related: ScreenSpot (pre-SS-E grounding benchmark), OSWorld (multi-step CUA benchmark).
