# Reflective Fine-Tuning
*Depth — turn simulated agent failures into targeted SFT data by rolling back to the pivotal turn and retrying with an audit-generated reflection.*

**TL;DR:** When an agent fails a simulated task, don't just throw the trajectory away — identify the turn where things went wrong, generate a reflection with an auditing agent, restart from that turn conditioned on the reflection, and keep the successful continuation as SFT data. All without labels or a reward model.

**Prereqs:** [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md), [../post-training/rl-prompt-curation.md](../post-training/rl-prompt-curation.md)
**Related:** [full-duplex-agents](full-duplex-agents.md)

---

## What it is

Agent training with rollouts has a data problem: most completed trajectories succeed (learn nothing new) or fail (hard to credit-assign). **Reflective fine-tuning** (ReFT) is a middle path specialized for agent SFT. It mines the *reasons* failures occurred and uses them as context for a targeted retry, keeping only the retries that now succeed.

Introduced in AuroRUA (2026) for VLA robot-use agents, but mechanically applicable to any simulated multi-turn agent: tool-use, coding, browser agents.

## How it works

For each failed rollout $\tau = (o_0, a_0, \ldots, o_T, a_T, \text{fail})$:

**1. Localize the pivotal turn.**
An auditing agent (a stronger model) reviews $\tau$ and identifies the earliest turn $t^*$ where the agent made a choice that led to failure. Can be as simple as "first action whose precondition was violated" or model-judged.

**2. Generate a reflection.**
At turn $t^*$, the auditor emits a short natural-language reflection: "the previous grasp missed because the gripper closed too early." This becomes part of the prompt for the retry.

**3. Restart from $t^*$ with reflection prepended.**
The simulator rolls back to state $o_{t^*}$. The agent is re-run from that point with the reflection in context. If the new rollout succeeds, keep the suffix $(o_{t^*}, a'_{t^*}, \ldots, o'_{T'}, a'_{T'})$ as training data — typically with the reflection prompt stripped out, so the agent learns the correct action without needing the audit at inference.

**4. SFT.**
Train the base agent on the curated successful suffixes. Iterate.

**Key design choice: overlapping tools.**
AuroRUA deliberately includes redundant tools in the agent's toolset (e.g. two ways to grasp). This makes failure signals cleaner — failures expose a specific tool-selection mistake, not generic incompetence.

## Why it matters

- **Failure data becomes positive data.** ReFT converts the majority of rollouts (the failing ones) into training signal, without any label or reward model.
- **Credit assignment is explicit.** Pivot localization gives the SFT signal a clean "start here, try again" boundary — avoids retraining on the already-correct prefix.
- **Transferable beyond robotics.** The same pattern — audit, localize, reflect, retry, keep successful suffix — applies to coding agents, tool-use agents, and any multi-turn environment with a deterministic reset.
- **Sim-to-real transfer.** AuroRUA trains only in simulation and transfers to real hardware; the reflective SFT data is a more concentrated signal than naive behavior cloning from demonstrations.

## Gotchas & tricks

- **Auditor must be stronger.** If the auditor is the same model as the agent, reflections collapse to "the agent should do what it just tried." Use a larger or specialized model for audits.
- **Reflection strip during training.** During SFT, don't train the agent to *produce* reflections — strip them from the prompt or the agent becomes dependent on receiving them at inference. (Alternative: train a joint reflect-then-act model if that's your deployment target.)
- **Simulator reset must be exact.** Partial-rollback artifacts (e.g. physics state not fully restored) create training data the agent can't learn from because the state distribution diverges from inference time.
- **Overlap-driven tool design.** Agents without redundant tools have ambiguous failure causes — was it the wrong action or the wrong tool? Introducing overlap adds a design knob that makes the audit cleaner.
- **Doesn't fix irrecoverable failures.** If the pivotal turn fails because the agent simply cannot do the task (capability gap), no amount of reflective restart will produce a success to learn from. ReFT amplifies competence; it doesn't create it.

## Sources

- Paper: *AuroRUA: Training VLMs into Open-Source Robot-Use Agents with Reflective Fine-Tuning* — Li et al., 2026 — [arXiv:2612.31345](https://arxiv.org/abs/2612.31345)
- Related: *Reflexion: Language Agents with Verbal Reinforcement Learning* — Shinn et al., 2023 — inference-time reflection precursor.
- Related: *ReST / ReSTEM* — Gulcehre et al., 2023 — rejection-sampling-based SFT for RL agents.
