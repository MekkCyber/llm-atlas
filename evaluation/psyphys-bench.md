# PsyPhys-Bench
*Depth — a VLM benchmark for reading psychological and physiological states from faces.*

**TL;DR:** 10,110 test items from 21 public datasets that test whether VLMs can read **high-level** (emotion, eye state) and **low-level** (heart rate, respiration, recent exercise) signals from facial video. Across 31 VLMs, the high-level tasks are solved; the low-level ones aren't — the failure traces to encoders that discard the pulse/breath signal early. A 2B companion model, **PsyPhys-VLM**, with skin-color averaging and frame comparison, beats all 31 evaluated VLMs on the vital-sign tasks.

**Prereqs:** [README](./README.md), [multimodal/README.md](../multimodal/README.md)
**Related:** [causal-vit](../multimodal/causal-vit.md)

---

## What it is

A benchmark that isolates **what the vision encoder throws away**. High-level face tasks (emotion recognition, eye state) are effectively solved by any modern VLM; they can be done from heavily-pooled features. Low-level physiological tasks (heart rate from subtle skin color variation, respiration from chest motion, recent exercise from flushing + breathing cues) depend on frame-to-frame micro-signals that a typical SigLIP/CLIP-style encoder spatially pools away early.

## How it works

- **10,110 items** sourced from 21 public datasets covering face/video + physiology.
- Tasks split into two tiers:
  1. **Psychological** — emotion classification, eye-state detection, gaze direction.
  2. **Physiological** — heart rate (compared against contact sensors), respiration rate, recent-exercise detection.
- **Ground truth** for the physiological tier comes from contact sensors recorded alongside the video, so "correct" is defined numerically, not by annotator judgment.
- **31 VLMs** tested, open and closed, spanning 1B to frontier scale.

### Headline numbers

- All 31 VLMs solve emotion / eye state near ceiling.
- **None** of the 31 produce heart-rate or respiration numbers that correlate with contact sensors — the outputs are essentially noise around the prior distribution.
- **PsyPhys-VLM (2B)** — the authors' purpose-built model adds skin-color averaging across small patches over time and frame-to-frame comparison as explicit visual features. It beats all 31 on held-out physiological tasks and recognizes recent exercise better than any of them.

## Why it matters

- Clean, quantitative demonstration that **visual tokenization is a capability bottleneck**, not just a cost knob. For affect-aware or health-adjacent multimodal applications, encoder design is on the critical path, not an afterthought.
- A 2B model with the right inductive biases beats 50B+ VLMs — more parameters do not recover information the encoder destroyed.

## Gotchas & tricks

- Contact-sensor ground truth is ecologically valid but limits lighting diversity — the dataset skews toward reasonably-lit conditions.
- Vital signs change on second timescales; short clips (< 10s) hit a physical lower bound on achievable accuracy regardless of model.
- "Emotion" labels in source datasets are imperfect (actor-posed vs. natural); the benchmark inherits that noise.

## Sources

- Paper: *PsyPhys-Bench: Can Vision-Language Models Perceive Psychological and Physiological States from Faces?* — Li et al., 2026 — [arXiv:2612.13820](https://arxiv.org/abs/2612.13820)
