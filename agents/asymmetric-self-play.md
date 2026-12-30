# Asymmetric Self-Play

*Depth — an executor + supervisor pair that co-trains with a shared reward.*

**TL;DR:** Asymmetric self-play pairs two agents of *different sizes* and *different roles* — a small executor that takes actions, and a larger supervisor that plans, corrects, grades, and takes over on hard sub-tasks. Both are updated under a shared reward that combines task success with a *fewer-steps* bonus, so both models learn to finish tasks faster through complementary roles rather than symmetric competition. SpeedCUA (2026) uses a 4B executor + 27B supervisor and reports state-of-the-art task scores on OSWorld-Verified / OSWorld 2.0 among comparably sized specialized computer-use models.

**Prereqs:** [../post-training/_rl.md](../post-training/_rl.md), [../post-training/grpo.md](../post-training/grpo.md)
**Related:** [README.md](README.md) · [../post-training/_rewards.md](../post-training/_rewards.md)

---

## What it is

A reinforcement-learning recipe for agent systems with *complementary* roles. Two agents:

- **Executor** — small (e.g., 4B), fast, generates concrete actions (GUI clicks, code snippets, tool calls).
- **Supervisor** — larger (e.g., 27B), produces plans, corrects the executor mid-trajectory, grades the final result, and can take over sub-tasks the executor fails on.

Both are stochastic policies trained under one shared reward. Unlike classical (symmetric) self-play — copies of the same agent competing with each other — the policies here are *asymmetric by construction*: different parameter counts, different inputs, different action spaces.

The "self-play" framing comes from the loop: each agent's policy generates data for the other. The supervisor's grading and takeover behavior shapes the executor's policy; the executor's trajectories shape the supervisor's grading. Both models update together.

## How it works

Per episode:

1. **Supervisor plans.** Produces a task decomposition and an initial plan.
2. **Executor acts.** Takes actions in the environment (clicks, keystrokes, code) following the current plan.
3. **Supervisor monitors.** At each step, the supervisor can inject a correction, replace the plan, or *take over* and execute the sub-task itself.
4. **Task evaluation.** The environment returns a success signal at the end.
5. **Shared reward.**

   $$
   R = r_{\text{success}} - \lambda \cdot \text{(number of steps)}
   $$

   Both agents receive the same scalar $R$ (or a role-specific decomposition of it).

6. **Joint update.** Both policies are updated — with GRPO-style group-relative advantages — under the shared reward.

The *fewer-steps* term is load-bearing: without it, the supervisor would default to taking over (safer) and the executor would never improve. With the latency penalty, the supervisor is incentivized to let the executor try first and only step in when needed, teaching the executor to solve more sub-tasks independently over time.

## Why it matters

- **Scales the planner, keeps the executor cheap.** Serving a 27B planner is tolerable when it only runs occasionally for planning and grading. Serving a 4B executor for every click is cheap. Asymmetric self-play lets you have the capability of a 27B system at near-4B latency on easy sub-tasks.
- **Latency as a first-class RL signal.** The step-count penalty is a direct training signal for what production deployments care about. Most agent RL optimizes only success rate.
- **Breaks the monolithic-agent default.** Most computer-use agents are single monolithic models. SpeedCUA shows a size-asymmetric pair beats both a 27B monolith and a 4B monolith on the same tasks.
- **Template for other complementary-role setups.** The pattern — small actor + large planner/grader under a shared reward — generalizes to code agents (coder + reviewer), research agents (searcher + synthesizer), long-horizon workflows.

## Gotchas & tricks

- **Choose size ratio deliberately.** 4B / 27B works; 7B / 70B may be overkill. The planner needs to be meaningfully more capable than the executor, but the gap shouldn't be so large that the planner takes over everything.
- **Step-count coefficient is sensitive.** Too high → supervisor disengages (both agents act as if alone, no synergy). Too low → supervisor dominates. Needs careful tuning per task class.
- **Reward attribution can be subtle.** Who "gets credit" when the supervisor takes over? SpeedCUA gives the supervisor's takeover the supervisor's reward signal, but attributes the overall success to both; variations exist.
- **Not true self-play.** Classical self-play has copies of one policy generating mutually adversarial data. Here the two policies are cooperative, not adversarial — the "play" is against the environment, with role differentiation.
- **Evaluation needs latency-aware benchmarks.** Standard task-success benchmarks miss the main win (speed). The paper introduces Realtime-Bench to capture this.

## Sources

- Paper: *Real-Time Computer Use Agents with Asymmetric Self-Play* — Qu, Zhou, Liang, 2026 — [arXiv:2612.41976](https://arxiv.org/abs/2612.41976)
- Related: classical self-play (AlphaGo, AlphaZero) — symmetric baseline this contrasts with.
- Related: OSWorld-Verified, OSWorld 2.0 — the computer-use benchmarks used.
