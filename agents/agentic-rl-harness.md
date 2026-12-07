# Agentic RL Harness (EviPilot)
*Depth — code-based harness that turns visual VQA into training for embodied tool-use agents.*

**TL;DR:** Embodied VLMs need to learn when to invoke perception/spatial tools, how to combine their outputs, and how to revise on execution feedback — but simulator-based training is expensive and doesn't match deployment. EviPilot trains a VLM through a *code-based* harness that fixes visual inputs during training while keeping reasoning fully interactive: a persistent Python workspace lets the model compose tools, compute over their outputs, and reuse intermediate results. Training stacks cold-start SFT with agentic RL under *verifiable answer rewards* (RLVR-style). The resulting policy transfers zero-shot to VIGIL and EmbodiedBench without any simulator rollouts during post-training.

**Prereqs:** [../post-training/rlvr.md](../post-training/rlvr.md), [../post-training/_rl.md](../post-training/_rl.md)
**Related:** [../post-training/rl-prompt-curation.md](../post-training/rl-prompt-curation.md), [grounded-policy-learning](grounded-policy-learning.md)

---

## What it is

A training recipe that uses *visual questions* (static VQA tasks with tool access) as a cheap proxy for embodied *execution* trajectories. The claim is that the tool-chaining and feedback-revision skills learned on static-input VQA carry over to live embodied benchmarks — so RL training no longer depends on expensive simulators.

## How it works

1. **Code-based harness.** The agent operates inside a persistent Python workspace. It can call perception tools (object detection, depth, pointing) and spatial tools (geometric estimation), chain their outputs programmatically, and keep intermediate results in Python variables across turns.
2. **Fixed inputs, interactive reasoning.** During training, the *visual input* to each task stays fixed, but the *reasoning* is fully interactive: the model executes code, inspects feedback, revises its computations, and only then emits the final answer.
3. **Cold-start SFT.** A small SFT stage imitates reference code-based trajectories, so the base VLM learns the harness's calling convention before RL starts.
4. **Agentic RL under verifiable rewards.** RLVR-style reward on the final answer (a verifier checks correctness). Standard GRPO/PPO updates with a KL anchor to the SFT policy.
5. **Zero-shot transfer.** After training on visual questions, the same policy is deployed on VIGIL and EmbodiedBench — closed-loop embodied tasks — with no simulator rollouts in the loop.

Across 12 visual benchmarks and closed-loop embodied evaluations, EviPilot beats the base VLM using the same harness; further RL on VIGIL training tasks improves performance.

## Why it matters

Decouples the cost of agentic RL training from the cost of simulation. "Visual question → execution" is a general recipe for any embodied VLM where simulation is expensive or doesn't match deployment. Trajectory analyses show the trained policy actually acquires the target skills — task-dependent tool invocation, feedback-guided revision, and evidence acquisition from updated observations — rather than overfitting to the VQA prompts.

## Gotchas & tricks

- A persistent Python workspace is load-bearing: forcing the model to re-call a tool for each intermediate throws away the composition advantage the harness is meant to teach.
- Verifier design matters as much as in any RLVR setup — weak verifiers invite the reward-hacking failure modes catalogued in [../post-training/reward-hacking.md](../post-training/reward-hacking.md).
- Training on static images only works because the harness's *reasoning* is interactive; dropping either the persistent workspace or the feedback loop breaks zero-shot transfer.

## Sources

- Paper: *From Visual Questions to Execution: Learning Embodied Agents via Evidence-Grounded Agentic Post-Training* — Hu, Jiang, Chen, Gu et al., 2026 — [arXiv:2612.05163](https://arxiv.org/abs/2612.05163)
- Project page: https://xpeng-robotics.github.io/EviPilot
