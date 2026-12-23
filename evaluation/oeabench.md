# OEABench
*Depth — fine-grained evidence-attribution benchmark for omni (vision+audio+text) models.*

**TL;DR:** 5,154 fine-grained questions across 10 directed tasks, designed so you can tell *why* an omni model got a question wrong: missed segment, intra-modal hallucination, cross-modal interference, or wrong modality attribution. Controlled audiovisual composition plus option-provenance annotations enable surgical interventions (evidence deletion, text intervention) that aggregate benchmarks can't deliver.

**Prereqs:** [evaluation/README](README.md)
**Related:** [multimodal/README](../multimodal/README.md), [interpretability/README](../interpretability/README.md)

---

## What it is

A benchmark targeted at the *evidence-attribution* failure mode of omni models — models that take image, audio, and text jointly. Instead of reporting one accuracy, OEABench attributes errors to specific failure categories through controlled perturbations.

## How it works

Per question:

1. **Controlled composition.** Audiovisual stimuli are constructed so the correct answer depends on a known modality segment (e.g., visual object X at time t, or a non-speech sound S).
2. **Option provenance.** Each multiple-choice option is annotated with which modality it is supported by, lets the eval distinguish correct-for-right-reason from correct-for-wrong-reason.
3. **Two surgical interventions:**
   - *Evidence deletion*: remove the correct-modality segment; model should abstain or drop in confidence.
   - *Text intervention*: perturb the modality-grounding cue in the prompt; model should re-attribute evidence.
4. **Attribution scoring.** Error class is inferred from the pattern of answer changes across intervention conditions, not from a single pass/fail.

## Why it matters

- **Omni evaluation has been noisy.** Aggregate audiovisual accuracy hides which modality is doing the work — many "omni" models are secretly video-with-audio-ignored.
- **Attribution is the piece that matters** for progress. Measuring it separately lets researchers target specific failure modes.
- The authors evaluate 17 open-weight and proprietary omni models and find cross-modal interference (one modality dominating the attribution) is the most common failure.

## Gotchas & tricks

- **Composition realism gap.** Controlled synthetic audiovisual stimuli are not fully natural; care is needed when extrapolating to in-the-wild performance.
- **Intervention leakage.** If the model can reconstruct the deleted segment from priors, evidence-deletion is uninformative. Paper reports which classes are robust to this.
- **Option-provenance coverage.** Only answerable if the correct answer has a clear single-modality grounding; ambiguous cases are filtered out of OEABench, which limits generalization to messy real-world queries.
- Scoring attribution requires *multiple runs per question* (original + interventions) — ~3–4× evaluation cost of standard benchmarks.

## Sources

- Paper: *Mind the Gap: Unraveling Cross-Modal Interference and Evidence Attribution in Omni Models* — 2026 — [arXiv:2612.19105](https://arxiv.org/abs/2612.19105)
