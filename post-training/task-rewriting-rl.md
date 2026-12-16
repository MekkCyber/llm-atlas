# Task-Rewriting RL (ArtRL)
*Depth — RL variant where a coding agent rewrites each failing task (instruction, env, reference, verifier) based on the policy's own rollouts.*

**TL;DR:** Fixed-task RL stalls on tasks that always fail or always succeed — no learning signal. ArtRL treats the *task set* as a mutable artifact: when a task yields zero signal, a coding agent reads the policy's rollouts and rewrites any part of the task (instruction, environment, reference solution, verifier). Four components: trace-guided rewriting, two-level task memory, decoupled verification, async task refresh. Takes Qwen3.5-9B from **22.2% → 40.2%** on Terminal-Bench 2.1 from a 1,235-task seed; fixed-task baseline reaches 31.0%.

**Prereqs:** [grpo.md](grpo.md), [rlvr.md](rlvr.md), [rl-prompt-curation.md](rl-prompt-curation.md)
**Related:** [../agents/README.md](../agents/README.md), [rejection-sampling.md](rejection-sampling.md), [reasoning/long-cot-rl.md](reasoning/long-cot-rl.md)

---

## What it is

An online data-adaptation layer that sits on top of standard policy-gradient RL (GRPO-style). The problem it solves: on agentic tasks, a static seed set contains tasks that are either too easy (saturate at 100%) or too hard (zero solve rate) for the current policy. Both regimes waste rollouts. ArtRL rewrites those tasks during training so the training distribution tracks the policy's capability frontier.

## How it works

Four cooperating components:

1. **Trace-guided rewriting.** A coding-agent rewriter reads the policy's rollouts on a stalled task and proposes edits. Any part of the task is fair game: the instruction wording, the environment setup, the reference solution (often wrong or ambiguous in seed sets), and the verifier (reward hacks are patched by fixing the verifier, not the policy).
2. **Two-level task memory.** A short-term buffer tracks recent rewrites per task; a long-term memory tracks stable rewrites that have proven useful across many policy iterates. Prevents churn on tasks that just need a one-off nudge vs. tasks that need persistent edits.
3. **Decoupled verification.** Verifier rewriting happens in a sandbox; the new verifier is cross-checked against ground-truth examples before being admitted. Keeps the rewriter from gaming its own reward.
4. **Async task refresh.** Rewriting is slow; async refresh lets RL training continue on current tasks while the rewriter processes stalled ones, then atomically swaps the new tasks into the pool.

## Why it matters

Three unlocks:

- **Curriculum emerges automatically.** The policy always sees tasks near its frontier because stale tasks get rewritten into harder (or more precise) variants.
- **Reward hacking patches at the source.** Instead of regularizing the policy against reward hacks post-hoc, ArtRL fixes the verifier that enabled the hack — a direct, structural intervention.
- **Seed-to-scale ratio improves.** A 1,235-seed set takes a 9B model from 22.2% to 40.2% on Terminal-Bench 2.1 — a +9.2 pp gap over fixed-task RL. Smaller seed budgets become viable because the rewriter is the multiplier.

## Gotchas & tricks

- **Rewriter quality is the ceiling.** If the coding-agent rewriter is weaker than the policy being trained, its edits inject noise. In practice the rewriter is a stronger frontier model held fixed during training.
- **Verifier rewrites can regress existing tasks.** Admission checks must cover prior-trained policies too, not just the current one, or a benign rewrite can break earlier solutions.
- **Memory needs eviction policies.** Unbounded task memory leads to runtime bloat; LRU eviction on long-term memory is reported to keep overhead stable.
- **Async refresh needs atomic swap.** Mid-epoch task mutation breaks GRPO advantage normalization unless swaps happen at epoch boundaries or at explicit refresh points.

## Sources

- Paper: *ArtRL: Adaptively Rewriting Tasks Online for Agentic RL* — Wang et al. (Meta / UC Berkeley / Princeton / UT Austin), 2026 — [arXiv:2612.21970](https://arxiv.org/abs/2612.21970)
- Benchmark: Terminal-Bench 2.1 — the headline agentic benchmark used.
