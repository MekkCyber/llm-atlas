# Riemann-8K
*Depth — mining a Lean formalization as a factory for verified reasoning training data.*

**TL;DR:** A single highly-developed Lean formalization (the Riemann hypothesis project) contains thousands of intermediate theorems and unfinished sub-proofs. Each is a verifiable training problem: replay the library up to that step, hand the remaining goal to a teacher model, let Lean verify the proof, keep what passes. The pipeline produces 8,058 verified demonstrations (Riemann-8K) and fine-tuning on it improves proof success on four public benchmarks.

**Prereqs:** [rlvr](../post-training/rlvr.md), [quality-filtering](quality-filtering.md)
**Related:** [post-training/reasoning/README](../post-training/reasoning/README.md)

---

## What it is

A method for turning a formal-math library into verified training data. Not a benchmark, not a model — a pipeline. The Riemann-8K dataset is the first instantiation; the method generalises to any sufficiently developed Lean/Rocq/Isabelle project.

## How it works

```
for each theorem T in formalization:
    for each proof-step boundary s in T:
        goal, context = replay_library_up_to(s)   # state of the proof assistant
        # treat (goal, context) as a training problem
        candidates = teacher_model(goal, context)
        for candidate in candidates:
            if lean_verify(candidate, goal, context):
                emit(goal, context, candidate)
```

Three design points:

- **Replay-based.** The goal at step `s` includes all facts available in the formalization up to that point — not just the global theorem statement. This gives the teacher model a realistic, grounded task.
- **Lean as cheap oracle.** No human expert judges the output; the proof either type-checks or doesn't.
- **Teacher-diversity.** Multiple open-weight teacher models propose candidates to broaden coverage.

Result: 8,058 fully verified (goal, context, proof) demonstrations from one formalization.

## Why it matters

Verified-reasoning data has been the bottleneck for math-focused training. Prior pipelines required hand-authored problems or expensive hallucination-filtering. This paper shows a single existing formalization can yield thousands of verified demonstrations at the quality SFT/RL needs. Fine-tuning three open-weight models on Riemann-8K improves proof success on four public benchmarks.

## Gotchas & tricks

- **Library size caps yield.** A sparsely developed formalization produces few training problems. The Riemann project happens to be unusually dense.
- **Goal-leak risk.** If the dataset is used to evaluate models that also see the formalization at test time, contamination is trivial. Decontamination against public Lean mathlib is essential.
- **Teacher capability floor.** Lean verifies syntax, not insight; a too-weak teacher produces only trivial proofs and the dataset degenerates.
- **Transfer across proof assistants.** The method is Lean-specific as written; Rocq/Isabelle versions would need their own replay harness.

## Sources

- Paper: *Riemann-8K: Mining a Riemann Hypothesis Formalization for High-Quality Verified Training Data* — Wei, Zou, Kong, Huang — SJTU — 2026 — [arXiv:2612.32252](https://arxiv.org/abs/2612.32252)
