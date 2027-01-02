# Ablation-Eval
*Depth — a 1,000-instance benchmark for LLMs' experimental-reasoning ability, covering both ablation-target identification and controlled-ablation design.*

**TL;DR:** **Ablation-Eval** (released with AbForge, 2027) tests whether a model can do the two halves of a good ablation study: (1) identify what the verification target of an experiment *should* be, and (2) design the controlled experiment that would test it. It is 1,000 instances drawn from real research settings, graded with task-specific rubrics, and positioned alongside AbGen and AblationBench as a broader measure of experimental reasoning.

**Prereqs:** [README.md](./README.md)
**Related:** [post-training/rlvr.md](../post-training/rlvr.md), [post-training/grpo.md](../post-training/grpo.md)

---

## What it is

Where typical reasoning benchmarks (MATH, AIME, MMLU) measure closed-answer problem-solving, Ablation-Eval targets *research* reasoning. Each instance poses a research scenario and asks the model to either:

- **Identify** the correct verification target — "what variable should this ablation isolate?"
- **Design** the controlled experiment — "produce an ablation plan that holds X fixed while varying Y."

This split matters: many models can critique an ablation after seeing it, but few can propose the *right* ablation unprompted.

## How it works

- 1,000 instances; each tagged by task (identification vs. design).
- Graded with task-specific rubrics — not free-form similarity, which lets a model coast on fluent-sounding prose.
- Paired with an SFT+RL training recipe (AbForge) to show the benchmark is learnable and that its two halves respond to targeted RL signals.
- The companion reports gains on AbGen and AblationBench after training for Ablation-Eval, evidence the capability transfers.

## Why it matters

A concrete, graded capability benchmark for a bottleneck in AI-research assistance: *proposing* the experiment, not just critiquing it. Provides training signal for RLVR-style recipes that want structured, per-subtask rewards.

## Gotchas & tricks

- Rubrics for "design" tasks are the brittle part — watch for benchmark-overfit where a model produces designs that satisfy the rubric template but not the underlying scientific intent.
- Two-task split means sub-benchmark performance can diverge; report both numbers.
- Transferability claim to AbGen/AblationBench should be checked against training-data overlap.

## Sources

- AbForge: Advancing Experimental Reasoning in LLMs from Verification Targets to Controlled Ablation Design — Xu, Yang, Zhao (ZJU / Tongji / Yale), 2027 — [arXiv:2612.49973](https://arxiv.org/abs/2612.49973)
