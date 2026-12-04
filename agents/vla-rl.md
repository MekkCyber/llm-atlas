# VLA Post-training with RL + Distillation
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A post-training recipe for Vision-Language-Action (VLA) models: train a large VLA with pure-simulation RL on success rewards until it reaches high task success, then **distill the successful rollouts** into a much smaller student via rejection-sampled supervised fine-tuning. The student often *outperforms* the teacher on success rate because the curated rollout distribution is cleaner than the raw RL policy. Demonstrated by Neso — 27B teacher: 0.2% → 70.6% LIBERO-Spatial; 4B student: 71.6%.

**Prereqs:** [../post-training/grpo.md](../post-training/grpo.md), [../post-training/rlvr.md](../post-training/rlvr.md), [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md)
**Related:** [../post-training/_rl.md](../post-training/_rl.md)

---

## What it is

A VLA outputs low-level actions (end-effector poses, joint velocities) from text + visual + proprioceptive state. The standard training stack has two hard pain points:

- **Imitation data is scarce** and distribution-narrow — collecting human demos is expensive and covers a thin slice of the task space.
- **RL on raw robots is unsafe and slow** — exploration can damage hardware; wall-clock per episode is high.

The "RL + distill" recipe is the VLA analogue of the LLM reasoning-RL playbook: scale a model, teach it breadth with RL in a cheap environment (simulation), then compress its competence back into a small, fast student model that fits on-robot.

## How it works

Three stages:

1. **Simulation-RL on a large teacher**. Train a 20–30B VLA on a diverse simulator benchmark (e.g. LIBERO-Spatial) with sparse success rewards. Use GRPO-style rollouts or any verifiable-reward RL loop — the reward is simulator-provided ("did the task complete?"), so RLVR applies directly.

2. **Rollout collection and filtering**. Replay the trained teacher across the same (or broader) task distribution; keep only trajectories that end in success; optionally filter further by quality (smoothness, step count, risk).

3. **Distillation SFT on the small student**. Take a pretrained smaller VLA (e.g. 4B), supervised-fine-tune it on the filtered rollouts. The student inherits the teacher's *behavior* but gets a cleaner training distribution than the teacher saw.

Transfer: students generalize to new embodiments (dual-arm simulator, real OpenArm) zero-shot because the task distribution during RL covered enough variability.

## Why it matters

- **Reproduces the LLM-RL / distillation recipe for robots.** The same "scale, RL for breadth, distill for speed" pattern that drove reasoning gains on text now works on physical control.
- **Student > teacher on success rate** (71.6% vs 70.6% in Neso) because distillation smooths out the RL policy's noisy decisions. Precedent for a robot-use-model release in the sub-10B range being competitive with proprietary 20–30B systems.
- **Simulator-only RL is enough**: no on-robot RL. All the risky, slow parts happen in simulation.
- **Opens open-weights VLA.** The recipe is simulator-centric and uses commodity RL/SFT infrastructure.

## Gotchas & tricks

- **Success reward is sparse**: use dense shaped rewards or a curriculum during early RL, phase them out. LIBERO's built-in dense rewards help here.
- **Filter aggressively**: keep only the top ~20–40% of successful rollouts for distillation. The student's ceiling is set by the quality of trajectories it sees.
- **Match embodiments at inference, not training**: diverse training embodiments + careful prompt conditioning lets the student transfer zero-shot. Not the embodiment distribution per se — the *variety* is what matters.
- **Do SFT, not RL, for the student**: RL on the small student negates the point (slow, unstable) and usually makes it worse than the distilled version.
- **Keep a slice of real demos** in the SFT mix — pure simulator rollouts miss real-sensor noise.

## Sources

- Paper: *Neso: Unlocking Robot-Use Capability in LLMs Efficiently via Reinforcement Learning* — 2026 — [arXiv:2612.02557](https://arxiv.org/abs/2612.02557).
- Related: LIBERO benchmark; RT-2 / OpenVLA / Qwen-VLA for VLA backbones; DeepSeek-R1 for the "distill after RL" pattern.
