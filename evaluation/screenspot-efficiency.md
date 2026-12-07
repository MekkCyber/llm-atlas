# ScreenSpot-Efficiency (SS-E) and H-GATE
*Depth — a GUI-grounding benchmark that scores agents against human expert completion times.*

**TL;DR:** SS-E is a 9,160-task GUI-grounding benchmark built from real screen recordings across 36 scenario types on diverse devices, with every task annotated by a human expert's completion time. The paired H-GATE metric evaluates accuracy and latency *jointly* against those per-task references, so test-time tricks that trade latency for a few points of accuracy no longer get a free ride. On SS-E, frontier agents approach human efficiency on simple clicks but collapse on small targets, dense interfaces, and time-sensitive reactions.

**Prereqs:** [livecodebench](livecodebench.md), [humaneval](humaneval.md)
**Related:** [ifeval](ifeval.md), [codeforces-benchmark](codeforces-benchmark.md)

---

## What it is

SS-E is a benchmark for *computer-use* agents: given a screenshot, click the correct pixel. The novelty is not the task but the annotation layer. Each of the 9,160 tasks has (1) a ground-truth target, (2) a human expert's completion time measured from a real screen recording, and (3) a scenario label (36 types — routine grounding vs time-sensitive reactions to interface changes or other participants' actions). Four existing grounding benchmarks are also re-annotated with expert times so H-GATE can score them too.

## How it works

For a task $t$ with human time $h_t$ and agent time $a_t$:

- The agent is scored only if it clicks the correct target (accuracy gate).
- Among accurate attempts, latency is normalised against the reference: slower-than-human loses points, faster-than-human earns them.
- H-GATE aggregates the per-task joint score across scenarios, so a method that boosts accuracy by extending reasoning or zooming will lose the H-GATE points it pays for in latency.

A sweep over visual-token budgets exposes the cost side explicitly: aggressive budget cuts crash accuracy, moderate cuts can improve joint efficiency, and the most-efficient configuration depends on the hardware tier.

## Why it matters

GUI-agent leaderboards had been driven into latency corners that make the top models unusable for real work. SS-E + H-GATE replace the "best accuracy at any latency" game with a human-referenced joint metric, and the evaluation pass (5 benchmarks, 7 GPU types, 14 model families, 38 models, 87 inference configs) is large enough to make hardware-aware ranking a first-class concern. The paper's bottom line — MoE grounding models and moderate token budgets occupy the efficient frontier — gives method authors a concrete target.

## Gotchas & tricks

- Human times are noisy on time-sensitive tasks; use the paper's released per-task reference rather than any single trial.
- Extended reasoning and zoom-and-crop generally *hurt* H-GATE even when they help raw accuracy; don't tune on accuracy alone.
- The "most efficient model varies with hardware" result means a single-GPU leaderboard is misleading — pick the scenario's typical hardware before reporting numbers.

## Sources

- Paper: *Time to Ground: Can GUI Grounding Match Human Efficiency?* — Dang et al., 2026 — [arXiv:2611.41659](https://arxiv.org/abs/2611.41659)
- Project page: https://dang-ai.github.io/ScreenSpot-Efficiency/
- Code: https://github.com/DANG-ai/ScreenSpot-Efficiency-Code
