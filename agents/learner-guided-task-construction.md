# Learner-Guided Task Construction
*Depth — synthesize agent training tasks from the current learner's own attempts, with grafting operators.*

**TL;DR:** Instead of hand-authoring new agent tasks, use the agent's attempts on existing tasks to decide what to build next. Two mutation operators — **skill grafting** (attach a skill the agent fails at onto an existing task) and **state grafting** (start a new task from an intermediate state the agent reached) — plus a Builder/Author split that separates environment construction from verifier authoring. Introduced for terminal agents by Recursive Task Evolution (Huawei Noah's Ark / 2012 Labs, 2026): two evolution rounds, 5.8k reviewed trajectories, Qwen3.5-27B 42.7% → 62.6% pass@1 on Terminal-Bench 2.1.

**Prereqs:** [README](README.md), [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md)
**Related:** [../post-training/rl-prompt-curation.md](../post-training/rl-prompt-curation.md), [../data/_data-curation.md](../data/_data-curation.md)

---

## What it is

A generation loop for agent training data. Inputs: a current learner model, a bank of existing tasks, and an executable environment with verifiers. Output: a stream of new tasks that target the learner's current failure boundary.

The loop runs in rounds: *collect attempts → identify grafting targets → synthesize tasks → verify → SFT (or RL) → repeat*.

## How it works

### Grafting operators

Two operators turn attempts into new tasks:

1. **Skill grafting.** From failed trajectories, identify a specific skill the learner was missing (e.g., "parse a `tar.gz` without stdlib help"). Attach that skill as a precondition or an additional step inside an existing task's goal, producing a task whose solution now requires the missing skill.
2. **State grafting.** From any trajectory, snapshot an intermediate state the learner reached (file layout, env vars, running processes). Start a new task from that state with a new goal — the learner has effectively earned a new, non-trivial starting condition.

Skill grafting widens coverage along the capability axis; state grafting widens coverage along the environment axis.

### Builder / Author split

Two components run the synthesis:

- **Environment Builder.** Edits the sandbox (filesystem, env vars, pre-installed binaries) to implement the grafted change.
- **Verifier Author.** Writes the tests that score whether a new trajectory solved the new task.

Keeping these separate matters because the verifier must not be co-written with the task statement — otherwise the verifier reflects the author's chosen solution path instead of the task's actual goal, making the reward hackable.

### Review and data use

Both components are LLM-driven. A human (or stronger LLM) review step filters generated tasks before they enter the SFT pool. In the original paper this yields 5.8k reviewed trajectories after two rounds.

## Why it matters

- **Agents are bottlenecked on task supply, not on optimizer choice.** Learner-guided synthesis is a concrete, reusable source of tasks at the current failure boundary — cheaper than hand-curating and more targeted than random sampling.
- **Generalizes the [rl-prompt-curation](../post-training/rl-prompt-curation.md) idea.** Where Kimi curates prompts, this curates tasks: the same "steer the data by learner behavior" logic one level up the stack.
- **Composable with RL.** The SFT dataset produced here is a natural warm-start for agentic RL; the grafting operators also work as RL-prompt-curation rules in later stages.

## Gotchas & tricks

- **Author-Builder collusion silently breaks the verifier.** If the same LLM writes both the environment and the tests, it will choose a task whose test it already knows how to pass. Keep them separately prompted, and ideally use different models.
- **State grafting can reach unreachable states.** An intermediate state in a successful trajectory may be unreachable without the trajectory's prior tool calls; make sure the new task's preconditions include the state, not just its filesystem.
- **Over-grafting narrows coverage.** Repeated grafting onto the same base tasks creates a cluster of near-duplicates. Rotate base tasks and cap grafting depth.
- **Verifier quality compounds.** As with [rejection-sampling](../post-training/rejection-sampling.md), the filter bounds the ceiling; a lax verifier yields a model that merely pattern-matches on cue tokens.

## Sources

- Paper: *Recursive Task Evolution: Learner-Guided Task Construction for Terminal Agents* — Guo et al., Huawei Noah's Ark Lab & 2012 Labs, 2026 — [arXiv:2612.10994](https://arxiv.org/abs/2612.10994). Introduces skill and state grafting with the Builder/Author split; reports Terminal-Bench 2.1 42.7 → 62.6 on Qwen3.5-27B after two rounds.
