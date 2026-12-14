# Recursive Self-Play (for LLM post-training)
*Depth — a post-training paradigm in which the model generates its own tasks, learns from them, and repeats.*

**TL;DR:** Recursive self-play has the model propose new training tasks, solve them, then update on its own successful solutions. The loop runs iteratively: each generation of training data is harder than the last, producing a curriculum the model designs for itself. Scales well on capability benchmarks but introduces a named failure mode — **principle forgetting** — that needs explicit mitigation.

**Prereqs:** [_rl](_rl.md), [rlvr](rlvr.md), [grpo](grpo.md)
**Related:** [principle-retention](principle-retention.md), [rl-prompt-curation](rl-prompt-curation.md)

---

## What it is

A self-generating loop over four steps, run for $K$ rounds:

1. **Task generation.** The model (optionally given a seed task bank) proposes new tasks — problem statements, prompts, or interactive scenarios. In some variants it also proposes the grading rubric or unit tests.
2. **Rollout.** The model attempts each task, generating one or more candidate solutions.
3. **Verification.** A verifier (rule-based, a frozen LLM, or another rollout) accepts solutions that meet a correctness criterion.
4. **Training.** The accepted (task, solution) pairs are used as SFT data, as RL rollouts (GRPO-style), or both.

After each round, the "current" model generates the next round's tasks, so the training distribution is coupled to the model's current abilities. "Recursive" because the loop uses the just-updated model to seed the next round.

## How it works

Three choices determine behavior:

- **Who generates tasks** — only the policy, or a separate "task-generator" instance (e.g. a frozen earlier checkpoint)? The former grows faster but drifts more.
- **What verifies** — a rule verifier (strictest, bounded to verifiable domains), a frozen judge LLM (broader, hackable), or self-consistency over multiple rollouts (noisy).
- **How rounds are weighted** — fresh tasks only, mixture with reference tasks, or replay over all prior rounds.

Representative examples: Skill Self-Play (task generation over coding skills), Absolute Zero (self-play on math), Open-Endedness RL systems.

## Why it matters

Three structural advantages over human-written datasets:

- **No labeling bottleneck.** The policy generates tasks — the only humans in the loop are the verifier authors.
- **Adaptive difficulty.** Tasks tend to track the model's current frontier, reducing wasted compute on too-easy or unsolvable problems.
- **Open-ended scaling.** Within a verifiable domain, there is no principled limit on the number of self-generated tasks.

Recursive self-play is a leading candidate for *the* post-training paradigm beyond human-written RLHF data, and is already in use (under various names) in Qwen, Kimi, and DeepSeek reasoning pipelines.

## Gotchas & tricks

- **Principle forgetting.** As the model specializes to its self-generated tasks, it stops reliably following constraints from prior fine-tuning stages (format, safety, factuality). Mitigation: [principle-retention](principle-retention.md) via reference tasks + gradient projection.
- **Task-generator mode collapse.** If the generator conditions only on a few recent seeds, it funnels into narrow regions. Re-seed with held-out tasks each round.
- **Verifier hacks propagate.** Any flaw in the verifier gets amplified round over round, because the model learns to exploit it. See the D² test for a way to detect this. ([d2-test](../evaluation/d2-test.md))
- **Distribution shift.** Evaluate on held-out *non*-self-generated benchmarks each round, not just on the latest self-generated eval.
- **Compute asymmetry.** Rollout cost dominates; reduce the number of candidates per task as rounds progress to keep total cost tractable.

## Sources

- Paper: *Preserving Task Principles in Recursive Self-Play* — Yu et al., 2026 — arXiv:2612.14114.
- Prior art: *Skill Self-Play*, *Absolute Zero Reasoner*, *Voyager* skill-library work, *Self-Rewarding LMs*.
