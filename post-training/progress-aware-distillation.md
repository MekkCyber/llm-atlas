# Progress-Aware On-Policy Distillation (Δ-OPD)
*Depth — switching the distillation loss per step based on whether the student is making progress toward the reference answer.*

**TL;DR:** Standard on-policy distillation applies a single loss (usually reverse KL) at every state the student visits. On long multimodal agent trajectories this misfires: the student can keep *locally* agreeing with the teacher while *globally* going nowhere — a pathology the authors call **low-progress continuation**. Δ-OPD measures progress per step as the delta in the student's likelihood of the reference answer. Progressing steps use reverse KL; stalled steps use forward KL; stalled steps after a readiness level are masked out entirely. On Qwen3.5-4B, OmniGAIA accuracy 40.8% → 45.4% and budget-exhaustion drops.

**Prereqs:** [dpo.md](dpo.md), [grpo.md](grpo.md)
**Related:** [_post-training.md](_post-training.md), [rl-prompt-curation.md](rl-prompt-curation.md), [reasoning/length-penalty.md](reasoning/length-penalty.md)

---

## What it is

A modification of the per-step loss used in on-policy distillation of agent LLMs. The teacher is a stronger agent model; the student is distilled on *its own* rollouts. At each step, the training signal is one of three regimes selected by a cheap progress check.

Three regimes:

- **Reverse KL (mode-seeking).** Applied when the student's probability on the reference answer **increases** from step $t$ to $t+1$. Pulls the student toward the teacher's mode.
- **Forward KL (support-covering).** Applied when the student's probability on the reference answer **stalls or decreases**. Broadens the student's distribution so it doesn't get stuck in a confidently-wrong mode.
- **Masked.** Applied *after* the student has reached a readiness threshold and still keeps burning turns — these steps carry no learning signal.

## How it works

```
for each training rollout step t:
    p_t   = P_student(reference_answer | state_t)
    p_{t+1} = P_student(reference_answer | state_{t+1})
    Δ = p_{t+1} - p_t

    if Δ > ε       → loss_t = reverse_KL(student || teacher)
    elif readiness_reached and no progress → mask step (loss_t = 0)
    else           → loss_t = forward_KL(student || teacher)
```

- All rollouts are student-generated (on-policy).
- No reward model, no verifier, no new inference cost.
- The reference answer is assumed known at training time (standard in supervised distillation).

## Why it matters

Long multimodal agent rollouts expose a gap between local teacher-student agreement and global task progress. Agents that confidently match the teacher's distribution step-by-step still waste turns, exhaust budgets, and stall. Δ-OPD attaches a cheap, per-step *progress* signal — the delta in reference-answer likelihood — and uses it to switch loss form instead of adding a reward model.

On-policy distillation is becoming a workhorse for compressing frontier agent models into deployment sizes. Δ-OPD is a surgical fix to a real pathology in that recipe, cheap enough to adopt in any on-policy distillation pipeline that has reference answers.

## Gotchas & tricks

- Reference answer required. For agent tasks without a canonical reference, you can substitute "teacher's final answer" as the target of the progress check.
- The forward/reverse KL split exploits the known asymmetry: reverse KL contracts to teacher modes, forward KL spreads support. If you flip them, you make the pathology *worse*.
- The readiness threshold is a hyperparameter — too low and you mask useful learning; too high and low-progress continuation leaks through. Authors tune on held-out tasks.

## Sources

- Paper: Progress-Aware On-Policy Distillation for Multimodal Agents — Yang, Li, Li et al. — arXiv:2611.40952 — [AlphaXiv](https://www.alphaxiv.org/abs/2611.40952)
