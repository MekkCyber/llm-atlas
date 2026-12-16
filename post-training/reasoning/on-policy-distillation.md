# On-Policy Distillation (OPD)
*Depth — distill from teacher to student using the student's own rollouts as the training distribution.*

**TL;DR:** Classical distillation trains the student to match teacher outputs on *teacher-chosen* inputs (or on a fixed corpus). On-policy distillation (OPD) draws inputs from the student's *own* current rollouts, so the loss is concentrated at the exact states the student actually reaches. For same-architecture teacher/student pairs, OPD transfers policy preferences from a small synthetic budget without needing teacher logits. Appears as a core building block in SENS (self-evolution via OPD) and underlies the "minimal contrastive" variant in MinCPSD.

**Prereqs:** [../_post-training.md](../_post-training.md), [../grpo.md](../grpo.md)
**Related:** [long-cot-rl.md](long-cot-rl.md), [online-policy-mirror-descent.md](online-policy-mirror-descent.md), [../rejection-sampling.md](../rejection-sampling.md)

---

## What it is

A family of distillation methods where the state distribution used in the loss is the *student's current policy distribution*, not a static corpus and not the teacher's. The teacher (which may be a frozen copy of the student after an RL step, or a larger model, or a black-box API) acts as the target *on states the student visits*. Loss is typically KL(student || teacher) at those states, possibly with reward re-weighting.

Two canonical flavours in current practice:

- **Same-architecture OPD**: teacher is a post-RL copy of the student (SENS, MinCPSD). Transfers policy preferences cheaply because the two models share representations.
- **Cross-architecture OPD**: teacher is a stronger external model; loss is computed over student rollouts so capability transfer targets the student's gap regions, not the teacher's own trajectory.

## How it works

Pseudocode for same-architecture OPD in a self-evolution loop:

```
teacher = run_RL_update(student)              # a post-RL copy of the student
for step in distillation_steps:
    q ~ problem_distribution
    rollout = student.sample(q)               # on-policy trajectory
    target_logits = teacher(q, rollout)       # teacher reads student's own rollout
    loss = KL(student(q, rollout) || target_logits)
    student.update(loss)
```

Key design choices:

- **Rollouts come from the student** — this is what makes it *on-policy*. Importance-sampling corrections are unnecessary since the sampled distribution matches the eval distribution.
- **Teacher conditioning** varies: pure logit matching (same-arch) or hint-conditioned matching (MinCPSD's "minimal contrastive" variant).
- **Round structure**: each round, the student becomes next round's teacher after an RL step, re-opening the capability gap for distillation to close.

## Why it matters

OPD threads the needle between pure SFT (cheap, but off-policy) and pure RL (on-policy, but credit-assignment-noisy). On student-visited states, the teacher's preference signal is dense (every token has a target); on states the student never reaches, no training mass is wasted. For self-evolution loops like SENS, OPD lets a small synthesis budget (1k cold start → tens of thousands of synthesized problems) steer a 4B model's math average by **+24.28 pp** across nine rounds without any external problem bank.

## Gotchas & tricks

- **Mode collapse risk.** If the student is already overconfident, its rollouts are low-entropy; teacher targets at those states are redundant and the loss stalls. Mitigation: temperature-sample the student, mix in exploratory rollouts.
- **Teacher drift.** If each round's teacher is a post-RL copy of the previous student, teacher quality is bounded by the RL step. Pair OPD rounds with [GRPO](../grpo.md) that has verifiable rewards, not reward-model shaping, to avoid drift accumulation.
- **Not the same as DAgger.** DAgger also samples on-policy but relies on an *external expert* at those states; OPD's teacher can be the student itself post-update.
- **Hint-conditioned variant** (MinCPSD): teacher reads a failed student chain and writes a short hint, student is conditioned on hint vs. placebo, contrastive loss on hint-vs-placebo student outputs. Preserves the on-policy spirit while making the training signal well-defined against a *black-box* teacher.

## Sources

- Paper: *SENS: Self-Evolving LLM via OPD for Needs-Driven Synthesis* — Zhang et al. (IDEA / CAS / HKUST-GZ), 2026 — [arXiv:2612.20551](https://arxiv.org/abs/2612.20551)
- Paper: *Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation* — Zhang, Lu, Dou (Imperial / UGA), 2026 — [arXiv:2612.17933](https://arxiv.org/abs/2612.17933)
