# Needs-Driven Synthesis
*Depth — generate synthetic problems targeted at the model's current capability gaps, measured by token-level KL divergence.*

**TL;DR:** Instead of synthesizing problems from a fixed template or human-authored seed set, train a *synthesizer* whose reward is amplifying the token-level KL divergence between a teacher copy (post-RL) and a student copy of the same base model. Each round: probe gaps → synthesize problems at those gaps → transfer via [on-policy distillation](../post-training/reasoning/on-policy-distillation.md) → run GRPO → form next teacher. Introduced in SENS; takes Qwen3-4B from a 1k-problem cold start to a **+24.28 pp math average** across nine rounds without any external problem bank.

**Prereqs:** [_data-curation.md](_data-curation.md), [quality-filtering.md](quality-filtering.md), [../post-training/reasoning/on-policy-distillation.md](../post-training/reasoning/on-policy-distillation.md)
**Related:** [../post-training/grpo.md](../post-training/grpo.md), [../post-training/rl-prompt-curation.md](../post-training/rl-prompt-curation.md), [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md)

---

## What it is

A self-synthesis scheme where the generator's reward is *how much the model's current weakness it exposes*, not surface complexity. Concretely, "weakness" is measured as token-level KL divergence between teacher and student outputs on a candidate problem: large KL means the student's current policy diverges sharply from the teacher's (which has already absorbed a prior RL round), so the problem sits in a *needs-driven* gap. The synthesizer is trained to amplify this gap; the resulting problems feed the next round of OPD + RL.

## How it works

Starting from a shared base model, forked into student and teacher copies, SENS runs:

```
cold_start = 1024 external math problems
teacher = GRPO(student, cold_start)           # one external round
for round in 1..9:
    synthesizer.reward = KL_token(teacher(q) || student(q))   # amplify divergence
    new_problems = synthesizer.generate(N)                     # inside a fixed finite-integer interpreter
    student = OPD(student, teacher, new_problems)              # transfer preferences
    problems_rl = select(new_problems,
                         by = KL_token × verifiable_accuracy_advantage)
    student = GRPO(student, problems_rl)
    teacher = student                                          # next round
```

Key moves:

- **Divergence × accuracy-advantage selection.** Not every high-KL problem is useful — some are high-KL because the teacher is also wrong. Combining KL with verifiable accuracy advantage (teacher solves it, student doesn't) isolates the real gaps.
- **Same-architecture OPD.** The shared base means small synthetic budgets reliably transfer preferences; this is what makes the loop work without a massive synthesis step.
- **Fixed interpreter.** Problems are constrained to a finite-integer interpreter so the verifier is always reliable; no human labels, no external tools.

## Why it matters

The "running out of data" worry for RL post-training has two fixes: harvest more human problems, or synthesize better. Needs-driven synthesis is the first scheme to make the synthesis target *data-driven*: the model points at its own gaps, the synthesizer generates problems there, and the loop closes. 24.28 pp of math-average gain from a 1k seed — with transfer to geometry, continuous math, and coding — suggests this is a scalable alternative to ever-larger human problem banks.

## Gotchas & tricks

- **Synthesizer collapse.** If the synthesizer over-optimizes KL, it produces adversarial-looking garbage problems. Mitigation: pair divergence reward with verifier-accuracy constraints, cap problem complexity.
- **Teacher-student architecture coupling.** Cross-architecture OPD is far less sample-efficient; needs-driven synthesis as reported is tuned to same-architecture loops.
- **Interpreter scope sets ceiling.** A fixed finite-integer interpreter can represent most of grade-school through olympiad math but can't natively express analysis, probability, or higher structures without extensions. Extending the interpreter is a separate engineering problem.
- **Not a free scaling law.** Each round costs GRPO + OPD compute; diminishing returns after ~9 rounds reported.

## Sources

- Paper: *SENS: Self-Evolving LLM via OPD for Needs-Driven Synthesis* — Zhang et al. (IDEA / CAS / HKUST-GZ), 2026 — [arXiv:2612.20551](https://arxiv.org/abs/2612.20551)
