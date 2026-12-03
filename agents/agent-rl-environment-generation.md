# Agent RL Environment Generation
*Depth — closed-loop synthesis of training environments driven by the agent's own observed failures, as in EnvOpt.*

**TL;DR:** Agent post-training is rarely bottlenecked by the RL algorithm; it is bottlenecked by the quality and coverage of the environments the agent is trained in. EnvOpt-style methods close a loop between three artifacts: a **behavioral map** (clustering of observed trajectory failures), **iterative environment construction** (generate new tool-use environments that target the under-covered failure modes), and **target-conditioned context refinement** (adjust the training context per environment). All three couplings are necessary — ablating any one plateaus.

**Prereqs:** [../post-training/rlvr.md](../post-training/rlvr.md), [../post-training/rl-prompt-curation.md](../post-training/rl-prompt-curation.md), [README.md](./README.md)
**Related:** [../post-training/grpo.md](../post-training/grpo.md) · [../post-training/_rewards.md](../post-training/_rewards.md)

---

## What it is

A data-engineering loop for agent RL. Analogous to [rl-prompt-curation](../post-training/rl-prompt-curation.md) but for tool-using agents, where the "prompt" is really a whole environment (tools available, allowed actions, success criterion, initial state).

Each round produces: (a) a behavioral map of how the current policy fails, (b) new synthetic environments designed to hit those failures, and (c) refined context (system prompts, examples, tool docs) conditioned on each environment's target.

## How it works

1. **Rollout and trace.** Run the current agent on the current environment pool. Record full trajectories: tool calls, intermediate state, outcomes.
2. **Behavioral map.** Cluster traces by failure mode (wrong tool choice, bad argument shape, infinite retry, premature stop, hallucinated state). Each cluster is a *failure type* with representative traces.
3. **Environment construction.** For each under-covered failure type, synthesize new environments that specifically exercise it — new tool sets, new success criteria, new initial states — using an LLM environment-writer gated by a program verifier that the environment is actually runnable and that success is checkable.
4. **Target-conditioned context refinement.** For each new environment, refine the training context (prompt, tool docs, in-context examples) to point the policy at the target failure mode.
5. **Train.** Run RL (typically GRPO with a programmatic verifier) on the expanded pool. Rinse.

Evaluation benchmarks: τ²-Bench, BFCL-v4, and AppWorld. The target model improves substantially across rounds; a vanilla no-loop baseline shows no consistent round-over-round improvement.

## Why it matters

- **The algorithm is not the bottleneck.** On tool-use benchmarks, the gap between RL algorithms is small compared to the gap induced by environment coverage. This is the agent analog of "data > method" from pretraining.
- **Failure-driven curriculum.** Classical curricula pick prompts by difficulty; environment generation picks environments by *which failure mode they expose*. The latter is a sharper signal for what the policy still needs to learn.
- **Self-growing environment pool.** Once the loop works, the pool keeps expanding into the policy's current weakest areas without hand-curation.

## Gotchas & tricks

- **Environment verifier is load-bearing.** If the LLM environment-writer produces environments that are not programmatically runnable or where "success" is unverifiable, the whole loop produces noise. The verifier is the quality gate.
- **Behavioral clustering is open-ended.** Too few clusters miss failure modes; too many fragment them. Cluster granularity is a hyperparameter per task family.
- **Vanilla baseline collapse is telling.** If the no-loop baseline shows no improvement, something about the fixed environment pool is bottlenecking — either coverage or reward sparsity. The loop fixes the former; inspect your rewards if it doesn't help.
- **Context-refinement can mask capability gaps.** If refinement makes a failing environment easy via a verbose system prompt, the model is learning the prompt, not the underlying capability. Hold out refined-context environments from eval.
- **Overlap with prompt curation.** This is the agent-shaped generalization of [rl-prompt-curation](../post-training/rl-prompt-curation.md). Keep both in mind: curate what goes in, generate more of what's missing.

## Sources

- Paper: *EnvOpt: Closed-Loop Environment Optimization for Agent Post-Training* — Zhang et al., Microsoft Research, 2026, arXiv 2611.41901.
- Related: τ²-Bench, BFCL-v4, AppWorld benchmarks.
