# On-policy distillation (OPD)

*Depth — distill a teacher into a student by matching distributions along trajectories the student actually produces.*

**TL;DR:** Classical distillation matches the student $\pi_s$ to the teacher $\pi_t$ on sequences the *teacher* samples. **On-policy distillation (OPD)** instead samples trajectories from the **student**, scores the teacher's distribution at those states, and minimizes $\mathrm{KL}(\pi_t \| \pi_s)$ (or $\pi_s \| \pi_t$) along the way. Keeps the training distribution matched to inference, which closes the state-mismatch gap that plain distillation leaves behind. **Important failure mode:** if the teacher has privileged information the student lacks (gold evidence in a RAG setting), OPD can be *worse* than plain SFT — the teacher's trajectory stops being reachable from the student's distribution.

**Prereqs:** [../rejection-sampling](../rejection-sampling.md), [../_post-training](../_post-training.md)
**Related:** [../grpo](../grpo.md), [../dpo](../dpo.md)

---

## What it is

A distillation recipe that interleaves **student rollouts** with **teacher scoring**. Student generates tokens or steps; at each state along the student's rollout, the teacher's full next-token distribution (or logits) is used as the training target. Gradient on the student minimizes a KL to the teacher *at those student-reachable states*.

Compared to off-policy distillation (teacher samples, student imitates): the training distribution matches inference, so the student doesn't overfit to states only the teacher visits. Compared to pure RLVR: supervision is denser (distributional target per token, not a scalar at trajectory end).

## How it works

### The loop

```
for step in range(n_steps):
    prompts = sample_prompts()
    trajectories_s = student.sample(prompts)             # on-policy rollouts
    for (prompt, traj) in zip(prompts, trajectories_s):
        for t in range(len(traj)):
            p_t = teacher.logits(prompt + traj[:t])      # teacher distribution at student's state
            p_s = student.logits(prompt + traj[:t])
            loss += KL(p_t || p_s)                       # or reverse KL
    student.update(loss)
```

Variants differ on direction of KL (forward KL averages, reverse KL mode-seeks), on whether logits are used or just top-k, and on whether rollouts are full sequences or step-wise segments.

### Reachability, projection, compatibility (the three requirements)

OPD assumes three conditions that *are not automatic* when teacher ≠ student:

1. **Reachability** — the teacher's recommended next token at state $s$ is reachable in the student's output space. If the teacher has a vocabulary or capability the student lacks, the KL target is unreachable.
2. **Projection** — a sane projection exists from teacher-space to student-space (vocabularies, output heads). When heads differ in dimension or meaning, naive KL is mis-aimed.
3. **Compatibility** — the student's representation can be nudged toward the teacher's prediction by a gradient step at this state. A teacher that routes through privileged context the student can't see fails compatibility.

Violating any of these makes OPD fail — sometimes below plain SFT.

### The privileged-teacher pitfall

Giving the teacher more information than the student (gold retrieved passages in RAG, oracle hints, longer context) is intuitive but *backwards* for OPD. The informed teacher's trajectory drifts off the student's reachable manifold; the student ends up imitating a shadow of behavior it can't produce. The 2026-11-30 Privileged-OPD-for-RAG paper is the empirical record of this: privileged teachers consistently do **worse** than non-privileged ones in multi-hop RAG OPD, and plain SFT can beat privileged-teacher OPD.

Interventions that help: restrict the teacher to the student's reachable set (same context, same tools); project the teacher's logits onto the student's output distribution before the KL.

## Why it matters

- **Closes the state-mismatch gap of classical distillation.** The student is supervised at the states it actually visits at inference.
- **The default modern distillation recipe.** Tülu 3, Qwen family, and most 2025+ open releases use some OPD variant.
- **Composes with RL.** Add OPD on top of RLVR for the verifiable part, or use the teacher's dense per-token signal to shape the sparse reward.
- **Fails informatively.** The three-requirement lens (reachability / projection / compatibility) gives teams a checklist before they turn up the teacher's advantage.

## Gotchas & tricks

- **Direction of KL matters.** Forward KL $\mathrm{KL}(\pi_t \| \pi_s)$ averages across teacher modes (safer, broader student). Reverse KL $\mathrm{KL}(\pi_s \| \pi_t)$ mode-seeks (sharper student, risk of mode collapse).
- **Don't give the teacher privileges the student can't match.** This is the specific failure mode the Privileged-OPD paper documents: more teacher context → worse student.
- **Check reachability per-token.** Monitor a running metric for "fraction of teacher-recommended tokens in student's top-k" — a dropping number flags unreachability before the loss turns around.
- **Rollout length and teacher cost dominate.** OPD scales as (rollout length × teacher forward cost). Cache teacher logits when possible; use top-k targets instead of full distributions.
- **Not the same as RL with a learned reward from the teacher.** OPD uses the teacher's *distribution*, not its *preference*. If you only have scalar preference, you want DPO, not OPD.

## Sources

- Paper: *More Informed Teachers, Less Reliable Supervision: An Empirical Analysis of Privileged On-Policy Distillation for Retrieval-Augmented Generation* — Huang et al., CAS-IoA, 2026 — arXiv:2611.36826. Introduces the reachability / projection / compatibility framing and the privileged-teacher pitfall.
- Related: on-policy distillation lineage traces through imitation learning (DAgger, Ross et al., 2011) and modern LLM distillation recipes used in Tülu 3 and Qwen-family releases.
