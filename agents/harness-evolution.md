# Harness Evolution

*Depth — recursive LLM-driven improvement of the scaffold around a frozen policy, as an alternative to weight-space RL.*

**TL;DR:** An LLM agent's effective capability is the product of its **weights** and its **harness** — prompts, tools, planners, retrievers, scorers, verifiers. Harness evolution keeps the weights frozen and lets an outer LLM loop *edit the harness code* based on performance on a practice set, with a strict acceptance gate to prevent regression. Introduced as **SearchEvo**; reports open-web search-agent gains that transfer zero-shot across benchmarks — at no gradient-update cost.

**Prereqs:** [../post-training/rl-prompt-curation.md](../post-training/rl-prompt-curation.md), [../post-training/rlvr.md](../post-training/rlvr.md)
**Related:** [README.md](README.md) · [../evaluation/README.md](../evaluation/README.md)

---

## What it is

A search (or coding, or browsing) agent is a stack of layers wrapped around a frozen LLM:

| Role | Example layers |
| --- | --- |
| **Execution** (evolvable) | planner, retriever, filter, synthesizer |
| **Evaluation** (locked) | verifier, scorer, held-out judge |

The execution layers are plain code (Python, prompts, tool schemas). Harness evolution treats them as source code that an outer LLM can *propose edits to*, in the same way a programmer would refactor. The locked evaluation layers are the ground truth that keeps the proposer honest.

## How it works

Three loops:

1. **Rollout loop** — run the current harness on a 25% **practice split** of the benchmark. Record rewards from the locked evaluator.
2. **Proposal loop** — an outer LLM reads the current harness code + a sample of failing rollouts and emits a **diff**: changes to one or more execution-layer files. A diff might swap the planner's prompt, add a tool, re-order filtering, or introduce a new retrieval stage.
3. **Acceptance gate** — the proposed harness is accepted only if it clears a **three-state** gate on the practice split:
   - *Stability* — doesn't regress on a baseline set;
   - *Utility* — improves average reward by a threshold;
   - *Novelty* — the edit is meaningfully different from prior accepted edits (to prevent drift into a local optimum).

Accepted diffs are merged; rejected diffs are discarded. The loop iterates. At evaluation time the remaining 75% of the benchmark is held out and the final harness is scored on it.

## Why it matters

- **Zero weight updates.** Works with closed-weights models (GPT-5, Claude). Pairs naturally with weight-space RLVR on the same agent: evolve the harness around the RL'd policy, or RL the policy inside the evolved harness.
- **Transfers across benchmarks.** The SearchEvo paper reports harnesses evolved on DRACO practice tasks give zero-shot gains of up to **+15.9 points** on ResearchRubrics. Harness improvements often capture task-structure patterns that generalize.
- **Shorter dev loop than SFT or RL.** Each proposal is an LLM call plus a practice-split rollout; no gradient computation, no checkpoint management.

## Gotchas & tricks

- **Practice set contamination.** The proposer sees practice-set outcomes directly; harness code can accidentally memorize practice-set quirks. Rotate practice splits or keep a strictly held-out verifier.
- **Acceptance gate is the whole safety story.** Without stability and novelty checks the harness drifts into a brittle local optimum within a few iterations.
- **Evaluation layer must truly be frozen.** If the proposer can edit a layer that is used in the eval metric, it will find a way to short-circuit it — this is reward hacking at the harness level. See [../safety/reward-hacking.md](../safety/reward-hacking.md).
- **LLM-proposer errors.** The proposer sometimes emits non-compiling diffs. Run tests on the harness before letting it near the gate.
- **Composes with weight RL.** The two axes (harness, weights) optimize different things; SearchEvo authors explicitly position this as *complementary* to RLVR, not a replacement.
- **Open-ended tool addition** is the big win. The biggest practice-split jumps come from the proposer adding a genuinely new tool/stage, not from tweaking prompts.

## Sources

- Paper: *Rethinking Search Agents Beyond Weights: Harness Evolution via Recursive Self-Improvement* — Li et al., KlingAI Research, 2026 — [arXiv:2612.15230](https://arxiv.org/abs/2612.15230).
- Related: *Voyager: An Open-Ended Embodied Agent with LLMs* — Wang et al., 2023 — earlier work on LLM-driven skill-library evolution.
