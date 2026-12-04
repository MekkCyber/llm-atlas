# Self-Improving Agent Harness
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A loop where the agent **modifies its own scaffolding** (prompts, routing rules, retrieval policies), and each proposed modification is kept only when a utility verifier shows it measurably improves end-task performance. The policy (RL-trained) and the harness (edit-and-verify) co-evolve. Introduced by MemRSI on multimodal personal-memory benchmarks, with +8.6 judge-score points average across 4B / 9B / 27B managers and robust to swapping the downstream answer model (GPT, Claude).

**Prereqs:** [../post-training/grpo.md](../post-training/grpo.md), [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md)
**Related:** [../post-training/_rl.md](../post-training/_rl.md) · [../post-training/_rewards.md](../post-training/_rewards.md)

---

## What it is

Modern LLM agents use frozen scaffolding: a hand-crafted system prompt, retrieval rules, tool-selection policies, memory schemas. Improvements come from a human iterating on the prompt and re-running the eval. Self-improving harnesses automate this outer loop: the agent proposes edits to its own scaffolding, a verifier scores them against task utility, and edits are kept only when they improve utility.

Two components co-evolve:
- **Policy** — a model (often the memory manager or tool router) trained with SFT + a state-conditioned RL objective.
- **Harness** — prompts, retrieval rules, routing templates, memory-schema decisions — treated as a *learnable artifact*.

## How it works

Outer loop (harness evolution):
```
while not converged:
    failures   = diagnose_recent_failures(policy, harness, eval_set)
    proposals  = policy.propose_harness_edits(failures)
    for p in proposals:
        new_harness = apply(harness, p)
        utility     = verifier(policy, new_harness, eval_set)
        if utility > current_utility + margin:
            harness, current_utility = new_harness, utility
```

Inner loop (policy):
- SFT on a seed task-completion dataset.
- **State-conditioned RL** (GRPO family): reward shaped by the verifier's judge score at the *task level*, with KL anchor to the SFT reference.

Key design choices:
- **Verifier gate is strict**: edits are accepted only on measured improvement. This is essentially [rejection-sampling](../post-training/rejection-sampling.md) applied to the scaffold instead of to data.
- **Diagnosis is model-produced**: the policy itself produces failure summaries, so the proposal distribution is informed by what the model notices.
- **Edits are structured** (not free text): add retrieval filter, reorder tool-selection candidates, modify memory field — enumerable operations the verifier can evaluate quickly.

## Why it matters

- **Generalizes beyond prompt engineering**: the harness learned via co-evolution outperforms hand-tuned baselines, and gains *transfer* across answer models (GPT, Claude) — so the harness changes capture generic memory structure, not per-model prompt tricks.
- **Scales with policy size**: gains hold for 4B, 9B, 27B managers.
- **Composable with any policy-training algorithm**: the inner loop can be SFT, GRPO, DPO; the outer loop is algorithm-agnostic.

## Gotchas & tricks

- **Verifier must be trustworthy and cheap** — the loop runs it hundreds of times. Use a small answer-model-swap benchmark subset per step.
- **Overfitting to the verifier**: keep a held-out verifier for final acceptance decisions. The in-loop verifier is a cheap proxy.
- **Edit vocabulary matters**: too narrow (just prompt-string replacements) leaves most of the design space unreachable; too broad (arbitrary code edits) explodes the proposal distribution. Structured ops are the sweet spot.
- **Not the same as metacognition**: the agent is not learning *why* an edit works; it is rejection-sampling over edits. Call it harness RL, not self-reflection.
- **Policy-first, harness-second**: train a competent policy with RL before letting it edit the harness — an incompetent policy proposes bad edits.

## Sources

- Paper: *MemRSI: Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution* — 2026 — [arXiv:2611.36706](https://arxiv.org/abs/2611.36706).
