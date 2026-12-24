# Vision-Language-Action (VLA) Models
*Depth — take a VLM and add an action head so it can control an agent/robot — same training stack, one new output modality.*

**TL;DR:** A **VLA** is a VLM whose output modalities include actions (keyboard/mouse events, tool calls, robot joint commands) alongside text. Post-training is dominated by SFT on expert / curated trajectories and RL / rejection-sampling on rollouts. Mostly a VLM post-training problem, not a new architecture.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../agents/reflective-fine-tuning.md](../agents/reflective-fine-tuning.md), [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md)

---

## What it is

A **vision-language-action model** extends a vision-language base by introducing an **action vocabulary** the model can emit: discretized robot joint deltas, mouse/keyboard events, tool calls with structured arguments. The backbone is almost always a pretrained VLM; the additions are (i) action tokens or a lightweight action head, (ii) a training recipe that teaches the model to interleave perception-and-action rollouts with ordinary vision-language.

Early examples: RT-2, OpenVLA (robotics); Operator / Claude Computer Use (desktop). AuroRUA (2026) is a recent open-source robot-use VLA.

The label "VLA" is broader than robotics. **Computer-use agents** are VLAs over a desktop action space; **game-playing agents** are VLAs over controller inputs. The shared structure is the output modality.

## How it works

**Action-token design.** Two common choices:

- **Discretized action tokens.** Join the text tokenizer's vocabulary with $K$ action bins (per joint, per direction, per key). The model emits mixed text+action token sequences, and the action binning is decoded at inference. Keeps the LM loss unchanged.
- **Action head + regression head.** A small MLP on top of the final hidden state predicts continuous actions (joint velocities, pointer coordinates). Usually trained with an MSE/Huber loss alongside the LM loss. More sample-efficient for high-precision motor control.

Discrete tokens are the default for anything that fits LM-style training; heads are used when the action space is continuous and high-frequency.

**Post-training stages.**

1. **Action-SFT.** Expert demonstrations or teleoperated / scripted trajectories. Analogous to instruction SFT for VLMs.
2. **Self-rollout + rejection sampling.** Run the VLA in simulation (robotics: LIBERO / ManiSkill; desktop: OSWorld; browser: WebArena), keep successful rollouts as new SFT data.
3. **Reflective FT.** When rollouts fail, use an auditor to generate a reflection and retry from the pivot — see [reflective-fine-tuning](../agents/reflective-fine-tuning.md).
4. **RL (optional).** PPO/GRPO over rollouts with a verifier reward. More expensive, more sample-inefficient; often used at the end of training to polish.

**Sim-to-real for robots.** VLAs trained in simulation transfer to real hardware with a domain-gap cost. Standard practice is to include real teleop data in Stage 1, then do sim-only rollout training in Stages 2–3, and validate on real hardware without re-tuning.

## Why it matters

- **Shared stack with chat models.** A VLA trained on top of a frontier VLM inherits general reasoning, language, and vision for free. Robotics / agent teams don't need to re-solve those.
- **Scales with VLM progress.** Every VLM improvement propagates into VLAs with a short lag.
- **Unifies computer-use and robotics.** Both become "VLM post-training with a new output space," not two separate research lines.
- **Open-source traction.** 2025–26 has seen the first wave of trained, open-weight VLAs capable of real hardware control, mirroring the 2023 wave of open-weight chat models.

## Gotchas & tricks

- **Tokenizer collisions.** Adding action bins to an LM tokenizer must not collide with rare existing tokens; vocabulary expansion is the cleanest fix.
- **Latency vs. decode speed.** At 10 Hz control you need ~100 ms per action; decode throughput becomes the control-loop bottleneck. Discretized-token VLAs often use action chunking (emit $n$ actions per decode step).
- **Reward hacking in sim.** Shaped rewards tempt the VLA to exploit the simulator rather than learn the task. Prefer outcome rewards + rejection sampling over shaped-reward RL.
- **Data mix matters.** Over-weighting action-SFT causes language regression — the VLA stops answering plain questions well. Always include a language-maintenance mix.
- **Observation framerate.** Processing every frame is wasteful; subsample or train the VLA to emit "wait K frames" tokens.
- **Modality grounding.** A VLA that never *sees* its own hand in frame has worse manipulation performance; data design often matters more than model design.

## Sources

- Paper: *AuroRUA: Training VLMs into Open-Source Robot-Use Agents with Reflective Fine-Tuning* — Li et al., 2026 — [arXiv:2612.31345](https://arxiv.org/abs/2612.31345) — recent open-source robot-use VLA, reflective-FT post-training.
- Paper: *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control* — Google DeepMind, 2023 — the first large-scale VLA using a frontier VLM backbone.
- Paper: *OpenVLA: An Open-Source Vision-Language-Action Model* — Kim et al., 2024 — open-source reference.
