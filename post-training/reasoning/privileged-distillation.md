# Privileged Distillation (Robota-PD)
*Depth — teacher-via-advantages distillation that preserves the student's deployment observation space.*

**TL;DR:** Privileged distillation uses a teacher that has access to information the student doesn't — simulator ground truth, longer reasoning budget — to train the student through advantages / rewards in the same RL loop, never through teacher tokens. Robota-PD applies this to VLM robot-use agents. Robota-PD-Fast compresses existing agents' reasoning (2.5–2.7× fewer thinking tokens per turn on LIBERO and zero-shot RoboDojo); Robota-PD-Lite trains a new agent through an explicit perception harness and matches comparable RL-trained baselines at lower compute.

**Prereqs:** [../grpo.md](../grpo.md), [long2short.md](long2short.md)
**Related:** [length-penalty.md](length-penalty.md) · [long-cot-rl.md](long-cot-rl.md) · [../_rl.md](../_rl.md)

---

## What it is

A distillation scheme for RL-trained agents that preserves deployment-time observations. Standard distillation copies teacher outputs into student training data, which is a problem when the teacher's outputs depend on information the student won't have at inference time (privileged observations like simulator state, or privileged compute like a much larger reasoning budget). Privileged distillation instead has teacher and student share the environment state, but the teacher's role is to *shape advantages* for the student's RL update — not to supply tokens.

## How it works

Setup:

- **Student and teacher** start from the same observation at each step. The student sees only what will be available at deployment; the teacher additionally gets a privileged signal — simulator ground truth, 3D pose, or a higher reasoning budget.
- **No token copying.** The teacher never writes into the student's trajectory. Its influence is purely through the reward / advantage signal.
- **Advantage shaping.** For each student rollout, the teacher scores the trajectory (or individual steps) using its privilege. These scores become part of the student's advantage in a GRPO-style update.

Two instantiations:

1. **Robota-PD-Fast (reasoning compression).** Teacher is the same family's model run at a higher reasoning budget; teacher's advantages reward short-but-correct student trajectories. Over training, the student converges to the teacher's accuracy with 2.5–2.7× fewer thinking tokens per turn (on LIBERO and zero-shot RoboDojo).
2. **Robota-PD-Lite (fresh agent training).** Student trained from scratch with an explicit perception harness (modules that break visual observations into pose-like intermediates) and teacher advantages drawn from simulator state. Reported to match a comparable RL-trained baseline on LIBERO three-suite at lower compute, with improved 3D localization on real images and no regression on general VLM capability.

## Why it matters

- **Clean for VLM-RL agents.** Writing teacher tokens into the student trajectory would require the teacher's privileged observation to exist at the student's deployment — which it doesn't. Advantage shaping sidesteps this entirely.
- **Reasoning-compression generalizes.** Robota-PD-Fast's mechanism (reward short trajectories that match a longer-reasoning teacher) is directly applicable to any reasoning-heavy agent, not just robot-use. Cousin of [long2short.md](long2short.md).
- **Preserves general VLM capability.** The student's loss is RL, not supervised imitation; it doesn't overfit to teacher idiosyncrasies and doesn't regress on held-out non-robot tasks.
- **Simulator privilege is scalable.** Simulators produce ground-truth 3D state for free; using that as a reward signal lets you train agents whose deployment uses only camera observations.

## Gotchas & tricks

- **Teacher quality caps student quality.** If the teacher's advantages are miscalibrated, the student inherits the problem. Validate teacher scoring on held-out examples.
- **Reasoning-compression needs a good short-trajectory distribution.** Early in training the student may not generate short trajectories at all; use an initial length-anneal (start allowing long, shrink the allowance) to give the student a path.
- **Perception harness is a deliberate inductive bias.** Robota-PD-Lite's harness constrains the student's perception path into pose-like intermediates, which helps 3D localization but ties the architecture to a specific robotics prior. For non-robotics agents, pick a harness aligned to your task.
- **Not supervised imitation.** The student never sees teacher trajectories token-by-token. This is what makes the general-capability preservation work — and what makes the method slower to converge than imitation would be.
- **Advantages vs rewards.** The teacher writes into the advantage signal (post-baseline), not raw reward. For GRPO this means teacher influence is normalized by the student group's variance.

## Sources

- Paper: *Robota-PD: Compressing Reasoning and Accelerating Training in Robot-Use Agents via Privileged Distillation* — Wu et al., NVIDIA, 2026 — arXiv [2612.46308](https://arxiv.org/abs/2612.46308).
