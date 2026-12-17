# AV-DuplexBench
*Depth — a benchmark for full-duplex audio-visual assistants, cut by assistant state, cue modality, and expected behavior.*

**TL;DR:** Most VLM benchmarks are turn-based: the model reads an input, produces an output, and that's the evaluation. Full-duplex assistants (live audio-visual helpers that can listen and speak concurrently) fail in ways turn-based evals miss: interrupting themselves wrongly, ignoring visual cues while mid-speech, preserving behavior when they shouldn't. **AV-DuplexBench** carves the space along three axes — **assistant state** (speaking vs silent), **cue modality** (audio vs visual), **expected behavior** (change vs preserve) — yielding **nine tasks over 845 clips**. Best of 13 systems reaches **51.8 Overall Interaction Score**.

**Prereqs:** [evaluation README](README.md)
**Related:** [multimodal README](../multimodal/README.md)

---

## What it is

A benchmark targeting a specific gap in multimodal evaluation: *interaction dynamics in full-duplex systems*. The assistant and the user can both act at any time; the assistant's correct response depends not only on what the user said/showed but also on **what the assistant itself is doing** and **whether a visual or audio cue is more reliable right now**.

The score is an Overall Interaction Score aggregated over the nine tasks, with sub-scores for change vs preserve behavior, visual vs audio grounding, and speak-while-cued vs silent-while-cued regimes.

## How it works

Axis cuts:

- **Assistant state.** Is the assistant currently speaking (TTS mid-stream) or silent? Affects whether interruption is appropriate.
- **Cue modality.** Is the trigger an audio event (door closing) or a visual event (person entering frame)? Assistants should ground on the right modality.
- **Expected behavior.** Should the assistant *change* its current behavior (stop talking, switch topic) or *preserve* it (continue, ignore cue)?

Cross-producting these three binaries gives 8 combinations; the paper adds one additional task for a total of **9**. Each is instantiated with multiple clips (845 total) with ground-truth annotations about the correct assistant action and the timing window within which it should occur.

Evaluation: 13 systems benchmarked. Metrics include per-task accuracy, timing correctness, false-interruption rate, and the aggregated Overall Interaction Score.

## Why it matters

- **Exposes systematic failure modes.** All 13 systems struggle with "visual cue arrives while assistant is speaking" — the mid-speech-grounding case — and with the preserve/change tradeoff when cues are ambiguous.
- **Defines the target.** Real-time multimodal assistants need something to optimize toward; AV-DuplexBench gives them a measurable surface.
- **Separates grounding from timing.** Many benchmarks mix "did it know?" with "did it react in time?"; the axis cuts isolate them.

## Gotchas & tricks

- **Score ceiling.** 51.8 is the best current system — the benchmark isn't saturated, which is the point, but means absolute scores tell you more about the frontier than about a model's product readiness.
- **Audio synthesis for TTS-mid-stream cases.** Evaluating speak-while-cued requires simulating partial speech output; the paper describes the pipeline.
- **English-only.** Full-duplex timing is culture- and language-dependent; cross-lingual evaluation is out of scope here.

## Sources

- Paper: *AV-DuplexBench: Benchmarking Interaction Dynamics in Full-Duplex Audio-Visual Dialogue* — Zhang et al., 2026 — https://arxiv.org/abs/2612.11004
