# Hint-Contrastive Distillation (MinCPSD)
*Depth — distill a black-box thinking model by conditioning the student on a teacher-written hint and contrasting against a placebo hint.*

**TL;DR:** Distilling closed-weight reasoning models is hard: no logits, no chains, only final text. MinCPSD gets around this by having the teacher read a *failed* student chain, locate where it goes wrong, and write a short non-spoiling **hint**. A frozen copy of the student conditioned on that hint — calibrated against a **placebo hint** — becomes the training target. One round on Qwen3-4B lifts AIME/HMMT pass@4 from **2/41 → 13/41**, beating SFT and plain on-policy self-distillation baselines.

**Prereqs:** [../rejection-sampling.md](../rejection-sampling.md), [on-policy-distillation.md](on-policy-distillation.md), [long-cot-rl.md](long-cot-rl.md)
**Related:** [../../evaluation/aime.md](../../evaluation/aime.md), [orm.md](orm.md), [online-policy-mirror-descent.md](online-policy-mirror-descent.md)

---

## What it is

A distillation recipe that works when the teacher exposes only text: no logits, no internal chain, no fine-tuning of the teacher. The technique replaces "match the teacher's distribution" with "match the student's *own* distribution when given a teacher-authored hint, relative to a placebo baseline". The contrastive structure makes the training signal well-defined against a fully black-box teacher.

## How it works

Per training example:

1. **Collect failure.** Sample a student chain on a problem; verifier flags it wrong.
2. **Teacher hint.** Send the failed chain to the teacher (a black-box API call). Teacher returns a short *non-spoiling* note identifying the error class — not the answer.
3. **Placebo hint.** Generate a syntactically-matched but content-free placebo hint.
4. **Frozen-student forward passes.** Run a frozen copy of the student twice: once conditioned on the teacher's hint, once on the placebo. The hint-conditioned output is the positive target; the placebo-conditioned output is the negative baseline.
5. **Contrastive loss.** Train the live student to move toward hint-conditioned behavior and away from placebo-conditioned behavior at the same problem states.

Key properties:

- **Black-box compatible.** All the teacher provides is short text; no logits required.
- **Minimal budget.** "Minimal contrastive" refers to using *one* hint and *one* placebo per failure, not a sampled pool.
- **On-policy.** Student rollouts drive the training distribution — this is a variant of [on-policy distillation](on-policy-distillation.md).

Reported: Qwen3-4B pass@4 on hard AIME/HMMT problems **2/41 → 13/41 in one round**, outperforming SFT on teacher hints and plain on-policy self-distillation.

## Why it matters

Distillation from closed reasoning models (frontier APIs) has been bottlenecked by what the API exposes. SFT on teacher *final outputs* throws away the reasoning signal; trajectory distillation requires logits that closed APIs don't provide. Hint-contrastive distillation uses what the API *does* expose — short natural-language text — and routes it into a contrastive on-policy target. If it generalizes, this is a practical recipe for distilling frontier reasoning cheaply, with the hint-vs-placebo contrastive trick itself reusable as a general tool for aligning cheap students against expensive APIs.

## Gotchas & tricks

- **Non-spoiling hints are the hard part.** If the teacher hint leaks the answer, the student overfits to the hint and transfers poorly to unseen problems. Hint-filtering (regex, semantic check) is necessary in practice.
- **Placebo design matters.** Placebo hints must match the surface structure of real hints (length, formality) so the contrast isolates *content*, not form.
- **One round is not the ceiling.** The reported 2/41 → 13/41 is after a single training round; the paper doesn't yet report multi-round scaling.
- **Related to RLAIF but different.** RLAIF uses teacher preferences over response pairs; MinCPSD uses teacher *analysis* over single student failures. Different signal shapes, different cost profiles.

## Sources

- Paper: *Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation* — Zhang, Lu, Dou (Imperial College London / University of Georgia), 2026 — [arXiv:2612.17933](https://arxiv.org/abs/2612.17933)
