# Program-Authored Synthetic Data
*Depth — generate instruction-tuning data with a short program instead of another language model.*

**TL;DR:** Most synthetic instruction-tuning data is written by a teacher LM. **Program-authored synthetic data** flips this: a short program (a theorem generator, a deduction solver, a symbolic math engine) emits problem/solution pairs that are **correct by construction**, with no model-authored noise. Replacing **5–40%** of an instruction-tuning mixture with such data meaningfully improves reasoning-heavy evals (ProofWriter, FOLIO, BIG-Bench Hard multi-step), while general benchmarks stay mostly unchanged. Gains persist through subsequent RL on math. Introduced for multi-hop deduction by *Spinning Straw into Gold* (HU Berlin, Fundamental AI Lab, 2026).

**Prereqs:** [_data-curation](_data-curation.md), [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md)
**Related:** [quality-filtering](quality-filtering.md), [decontamination](decontamination.md), [../post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md)

---

## What it is

A synthetic-data recipe where the author is **a program, not an LM**:

- A small generator emits structured problems (multi-hop deductions, algebraic identities, theorem statements under a formal system).
- A paired solver — often the same program, or a trusted symbolic engine — emits the solution trace.
- The pair enters the SFT (or mid-training) mix as a standard `(prompt, solution)` pair.

Because the generator and solver are deterministic programs, every pair is **correct by construction**: no judge, no verifier, no re-filtering needed.

## How it works

### The multi-hop-deduction instance (paper)

The paper's concrete generator produces propositional / first-order deductions requiring $k$ inference steps. For each sampled problem:

- Generate premises and a goal consistent with a target depth $k$.
- Run a solver that produces a step-by-step derivation.
- Format as a natural-language instruction-response pair, with the derivation written as the solution.

Pairs land in the SFT mix at **5–40%** of total examples. Qwen2.5-7B is the base model.

### Reported effect

- Measurable improvements on **ProofWriter**, **FOLIO**, and **BIG-Bench Hard** multi-step subtasks after instruction tuning.
- Minimal change on general benchmarks (MMLU-style) — the targeted capability doesn't bleed into unrelated axes.
- The gain **persists through downstream RL on math**, i.e., a subsequent RL stage doesn't erase the deduction gain.

### Why program-authored data is distinct from distilled data

| Property | Teacher-LM-authored | Program-authored |
|---|---|---|
| Correctness | Noisy — teacher sometimes wrong | Correct by construction |
| Diversity | Broad, model-prior-biased | Narrow to the program's distribution |
| Hallucination risk | Non-zero | Zero (program defines truth) |
| Contamination risk | Teacher may have seen eval data | Controllable, program-independent |
| Capability transfer | General (language, style) | Specific to the program's task |

The right pattern is to combine both: broad teacher-LM-authored data for general instruction-following, plus a targeted program-authored stream for a specific capability where correctness is critical.

## Why it matters

- **Correctness floor for a capability.** For capabilities with a formal structure (deduction, algebra, program synthesis under a spec), program-authored data removes the teacher-noise ceiling that distilled data has.
- **Contamination-controllable.** Because the program generates data from scratch, the overlap with benchmarks can be bounded by construction. A fresh generator is immune to historical leakage.
- **Cheap to scale.** No teacher inference, no filtering, no judge. Scaling is CPU-bound and deterministic.
- **Composes with [rejection-sampling](../post-training/rejection-sampling.md).** Where rejection sampling filters model-authored candidates by a verifier, program-authored data skips the sampling step: the verifier *is* the generator.

## Gotchas & tricks

- **Narrow distribution risk.** Program-authored data tends to be regular — same templates, similar lengths. Mix with diverse natural-language data to avoid style collapse.
- **Format leakage.** If every program-authored prompt uses the same framing, the model learns the framing as a template; vary surface form or paraphrase a subset.
- **Keep the mixing ratio moderate.** 5–40% is the paper's useful range; beyond that, general benchmarks start to dip (the capacity is being redirected).
- **Watch for shortcut learning.** Correct-by-construction doesn't mean educationally diverse — the model may learn to pattern-match on program artifacts rather than internalize the reasoning. Spot-check completions on perturbed variants.
- **Decontaminate even so.** Program-authored prompts can still accidentally match benchmark prompts — run [decontamination](decontamination.md) on the generated set.
- **The approach generalizes beyond deduction.** Any task with a formal verifier or executable generator (SQL, regex, small theorem prover tasks) can use the same recipe; the paper happens to instantiate it for multi-hop deduction.

## Sources

- Paper: *Spinning Straw into Gold: Small Amounts of Synthetic Derivations Improve Reasoning in Instruction-Tuned Models* — Kopiczko, Haller, Asano, Akbik, HU Berlin / Fundamental AI Lab / UT Nuremberg, 2026 — [arXiv:2612.04365](https://arxiv.org/abs/2612.04365). Program-authored multi-hop deduction pairs, 5–40% mix in SFT, gains on ProofWriter / FOLIO / BBH that persist through math RL.
- Related: [rejection-sampling](../post-training/rejection-sampling.md) — the LM-authored sibling with a verifier filter.
