# Grounded Policy Learning (GPL)
*Depth — a counterfactual-reward RL recipe that forces computer-use agents to actually read the screen.*

**TL;DR:** Computer-use agents (CUAs) trained by imitation learning on human demonstrations often predict a plausible action from the instruction and prior actions *without conditioning on the current screen* — the demonstrations rarely include failures, so "likely action" is almost always right. GPL constructs counterfactual state pairs that keep instruction and history fixed but realistically perturb the current screen (or one screen element), and rewards the agent only for actions whose probability actually moves with the screen. On 1K AgentNet demos, OSWorld-Verified rises from 37.6%→48.0% on Qwen3.5-9B and 63.6%→68.3% on UI-Venus-2-9B.

**Prereqs:** [../post-training/_rl.md](../post-training/_rl.md), [../post-training/_rewards.md](../post-training/_rewards.md)
**Related:** [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md), [../post-training/rlvr.md](../post-training/rlvr.md)

---

## What it is

A reinforcement-learning stage layered on an imitation-trained CUA. The reward is *screen-sensitivity*: the policy's output distribution must change when the current screenshot is edited into a realistic variant, with the instruction and action history held fixed. Because it never rewards "plausible for the task" behaviour, it closes the loophole that imitation learning opens.

## How it works

Each training example is a pair $(s, s')$ where $s$ is the real current state (screenshot + screen description that the agent writes before acting) and $s'$ is a realistic variant. Two variant constructors:

- **Description swap** — replace one sentence of the agent's screen description with a sentence that describes the previous or next screen.
- **Element swap** — replace one UI element in the screenshot with a similar element drawn from another screenshot.

The RL objective rewards the policy for taking the ground-truth action under $s$ but *not* under $s'$ — formally, higher log-likelihood on $(a^\star, s)$ than on $(a^\star, s')$ for the same instruction and history. A standard GRPO/PPO-style optimiser handles the update.

A separate benchmark, **CUASense**, scores an agent by how much its actions change when only the current screenshot is edited — a direct probe of the failure mode GPL targets.

## Why it matters

Imitation-trained CUAs have a documented blind spot: the screen. GPL is a cheap, small-data RL stage (1K demos) that measurably forces conditioning on vision, and CUASense gives a drop-in probe that other CUA recipes can report. The improvements hold on two base models and three benchmarks, suggesting the counterfactual-pair construction generalises.

## Gotchas & tricks

- Variants must be *realistic*: unrealistic $s'$ would let the agent learn a trivial distinguisher. The paper constrains variants to come from nearby screens or similar elements for exactly this reason.
- Reward-only training without a KL anchor can collapse the policy away from the imitation prior — keep the reference-model KL on, as in [post-training/_rl.md](../post-training/_rl.md).
- The CUASense index is sensitive to element-swap distribution; report it alongside OSWorld scores, not as a replacement.

## Sources

- Paper: *Grounded Policy Learning for Computer Use Agents* — Yang et al., 2026 — [arXiv:2612.04357](https://arxiv.org/abs/2612.04357)
- Code: https://github.com/yanghyeonseo/GPL
- Project page: https://gpl.hsyang.com/
