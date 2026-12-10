# Off-Policy Hindsight Distillation (OPHD)

*Depth — adds dense per-token supervision to a single GRPO training run by replaying the teacher's own rollouts off-policy on the student.*

**TL;DR:** OPHD is a drop-in replacement for GRPO that gets dense per-token distillation signal without a separate pre-trained teacher. A single training run plays two roles: the teacher takes standard GRPO steps; the student replays the teacher's rollouts off-policy, with importance weighting correcting the policy mismatch. There is no extra rollout infrastructure and no pre-trained teacher model — just one GRPO run that also distills itself.

**Prereqs:** [grpo.md](grpo.md), [_on-policy-distillation.md](_on-policy-distillation.md)
**Related:** [rlvr.md](rlvr.md), [ecos.md](ecos.md), [long-cot-rl.md](reasoning/long-cot-rl.md)

---

## What it is

Classical on-policy distillation needs *two* models: a frozen, pre-trained teacher plus the student that rolls out and matches it. That doubles memory and requires the teacher to exist before training starts. For verifiable-reward RL where no suitable teacher is pre-trained, you either skip distillation (sparse rewards only) or train a teacher first (double cost).

OPHD collapses this: the **teacher is the same training run, one GRPO step ahead**. Every GRPO batch generated for the teacher's update is also replayed through the student with importance correction. The student gets dense per-token supervision from the teacher's rollouts for free.

## How it works

Let $\pi_T$ and $\pi_S$ be the teacher and student heads (often the same backbone with separate adapters, or the same model at $t$ and $t-1$).

1. **Teacher step.** Standard GRPO: sample $G$ rollouts from $\pi_T$ per prompt, compute group-relative advantages, PPO-clipped update with KL to reference.
2. **Student replay.** Reuse the same rollouts $\{o_1, \ldots, o_G\}$. For each token $o_{i,t}$:
   - Compute importance weight $w_{i,t} = \pi_S(o_{i,t} \mid \ldots) / \pi_T(o_{i,t} \mid \ldots)$.
   - Loss: $w_{i,t} \cdot D(\pi_S, \pi_T)$ at that position, where $D$ is a KL or cross-entropy.
3. **Aggregate.** Sum per-token distillation loss across the batch; update student backbone jointly with teacher (shared backbone) or as a separate adapter.

Multi-domain extension (MOPHD) interleaves per-domain replays: the student sees teacher trajectories from several environments with domain-specific importance weights, producing a generalist from one teacher run.

## Why it matters

- **Drop-in GRPO upgrade.** Keep your GRPO pipeline; add a per-token distillation loss on the same rollouts. No new infrastructure.
- **No pre-trained teacher required.** The usual blocker for distillation in from-scratch RL recipes disappears.
- **Dense signal on sparse rewards.** Verifiable-reward RL gives one scalar per response; OPHD adds per-token density without changing the reward function.
- **Reported wins.** On Qwen3-8B across instruction-following, search QA, and τ²-bench, OPHD beats GRPO and multi-teacher on-policy distillation, and at lower training cost (no separate rollouts).

## Gotchas & tricks

- **Importance weights can explode** when the student lags far behind the teacher — standard clipping (e.g., truncated IS, same clip range as PPO) is essential.
- **Teacher is moving.** Unlike classical distillation, the teacher distribution shifts every step. The paper handles this by keeping teacher–student gap small (same backbone, shared steps) so IS weights stay near 1.
- **MOPHD domain routing** avoids catastrophic forgetting across tasks; naively summing per-domain losses underperforms.
- **Benchmarks reported** are at 8B scale; scaling behavior at frontier size is not yet established.
- **Not a free lunch on compute** — the student backward pass is extra work; the saving is compared to running a *separate* on-policy distillation pass.

## Sources

- Paper: *Off-Policy Hindsight Distillation* — Pandya & Nambi (Microsoft Research) — 2026 — [arXiv:2612.08251](https://arxiv.org/abs/2612.08251).
