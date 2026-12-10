# On-Policy Distillation

*Taxonomy — techniques that distill a teacher's behavior into a student while the student generates its own trajectories.*

**TL;DR:** Classical distillation runs the teacher on a fixed dataset and has the student match it. On-policy distillation (OPD) instead has the student generate the trajectories, then scores each generated token against the teacher's distribution. This gives dense per-token supervision on the student's own state distribution — the dominant failure mode of RL (sparse terminal rewards, high variance) and the dominant failure mode of offline distillation (coverage gap between teacher and student states) both go away. In 2025–2026 it has become the default way to transfer capability from a large RL-trained teacher into a deployable student.

**Related taxonomies:** [_rl.md](_rl.md) · [_post-training.md](_post-training.md) · [_rewards.md](_rewards.md)
**Depth files covered here:** [ecos](ecos.md) · [ophd](ophd.md) · [teacher-manifold-reachability](teacher-manifold-reachability.md)

---

## The problem

Large RL-trained reasoning teachers (R1-class, Kimi k1.5-class) are expensive to serve. Practitioners want a smaller, cheaper student with comparable capability. Three options:

- **Offline distillation SFT** — student imitates teacher completions on a fixed dataset. Suffers from a **coverage gap**: the student encounters states during deployment that the teacher's demonstrations never visited.
- **RL from scratch on the student** — sparse rewards, slow, and often fails to find solutions the teacher already has.
- **On-policy distillation** — student rolls out, teacher scores. Dense per-token signal on exactly the states the student visits.

OPD solves both coverage (the student's own rollouts) and density (every token gets a signal) in one move.

## The shared pattern

```
for each prompt q:
    student rolls out o = (o_1, ..., o_T) ~ π_student(· | q)
    for each token o_t:
        teacher scores p_teacher(· | q, o_<t)
        loss_t = D(p_student(· | q, o_<t), p_teacher(· | q, o_<t))
    update student on sum of loss_t
```

All variants differ in **what divergence $D$ is**, **how the teacher's targets are constructed** (raw, extrapolated, geometric mix), and **how samples are managed** (on-policy only or off-policy replay with importance weighting).

## Variants

| Technique | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| Vanilla OPD | Raw teacher logits as targets | No sharpening — student lower-bounded at teacher | Stable, cheap default |
| OPSD (reward-extrapolated) | Amplify teacher-student gaps to sharpen targets | Can collapse student entropy | Teacher is strong and close |
| [ecos](ecos.md) | Filter extrapolated targets by their entropy impact | Extra per-token compute | Scaling OPSD without collapse |
| [ophd](ophd.md) | Off-policy replay of teacher's own GRPO rollouts | No separate teacher run, one run only | Single-run RL + distillation combined |
| [teacher-manifold-reachability](teacher-manifold-reachability.md) | Geometric mixture of pre-RL & RL teacher + domain routing | More teachers to serve during training | Teacher is out-of-family / larger |

## How to choose

- **Same architecture, teacher sized up by RL** → vanilla OPD or ECOS. The student's manifold covers the teacher's.
- **Teacher is a larger same-family model** → teacher-manifold-reachability: mix pre-RL + RL and route by domain. Direct OPD will not reach the teacher.
- **Running a single GRPO job and don't want a separate teacher** → OPHD. Student replays the GRPO batches.
- **Scaling an existing OPSD recipe and seeing entropy collapse** → ECOS as a drop-in replacement.

## Adjacent but distinct

- [rejection-sampling.md](rejection-sampling.md) — offline distillation SFT on filtered teacher completions. Coverage gap, but cheaper per sample.
- [grpo.md](grpo.md) — RL on verifier rewards. No teacher distribution; OPD can be layered on top.
- [dpo.md](dpo.md) — distills a preference signal, not a teacher distribution. Different objective entirely.

## Sources

- Paper: *ECOS: Exploration-Calibrated On-Policy Self-Distillation* — Zhang et al., 2026.
- Paper: *Off-Policy Hindsight Distillation* — Pandya & Nambi, Microsoft Research, 2026.
- Paper: *Not All Teachers Are Reachable: A Statistical Manifold View of On-Policy Distillation* — Jing et al., ZTE, 2026.

---

## Conventions

- **Filename:** `_on-policy-distillation.md` (taxonomy prefix).
- **Folder:** `post-training/` — depth files it covers live here or in `reasoning/`.
- **Scope:** on-policy techniques only. Offline-distillation-SFT recipes stay under rejection-sampling and related depth files.
