# RSIBench
*Depth — can a fixed-weight model improve its own agent harness? A 4-domain, 5-round benchmark.*

**TL;DR:** RSIBench holds model weights *fixed* and measures whether the model can iteratively propose patches to its own open-source agent harness over 5 rounds, with an accept-only-if-training-score-up gate. The final patched harness is scored on **held-out** tasks across Terminal, Env-Learning, SWE, and Science. Seven frontier models tested in 2026: all seven gained on held-out tasks; Claude Opus 5 +8.33 pts, GPT-5.5 +0.55 pts. Cross-domain transfer is uneven.

**Prereqs:** [../agents/README.md](../agents/README.md)
**Related:** [../post-training/rejection-sampling.md](../post-training/rejection-sampling.md), [../safety/scheming.md](../safety/scheming.md)

---

## What it is

A benchmark aimed at a specific, tractable slice of "recursive self-improvement": with model weights *frozen*, can the model iteratively edit its own *agent harness* (prompts, tool definitions, scaffolding, control flow) to improve its own task performance?

This is distinct from (a) weight-level self-improvement (fine-tuning on own outputs — see on-policy self-distillation), (b) general agent evals (one-shot task completion), and (c) self-play / self-consistency tricks.

## How it works

### The loop

```
harness H_0 (open source baseline)
for round t = 1..5:
    model proposes patch Δ_t to H_{t-1}
    evaluate H_{t-1} + Δ_t on TRAINING tasks
    if score goes up:
        H_t = H_{t-1} + Δ_t
    else:
        H_t = H_{t-1}
```

The accept gate is strictly monotonic on the training distribution — rejected patches don't go into `H_t`. After 5 rounds, the final `H_5` is evaluated on **held-out** tasks the model never saw during the loop.

### Four task domains

- **Terminal.** Shell / bash task completion.
- **Env Learning.** Novel-environment adaptation (toy games, APIs the model hasn't seen).
- **Software Engineering.** SWE-style repo editing, debugging.
- **Science.** Scientific workflow execution.

Each domain has disjoint training and held-out task pools.

### Scoring

Primary metric: held-out task pass rate of `H_5` minus held-out pass rate of `H_0`, averaged across domains. Secondary: per-domain delta, cross-domain transfer (train on domain A, test held-out in domain B).

## Why it matters

- **Isolates "harness-level RSI" cleanly.** Weights are frozen, so improvement must come from scaffolding changes — a concrete, tractable near-term version of the RSI question.
- **Separates training-score gains from real capability.** The hold-out split prevents the obvious failure mode of a model that merely reward-hacks its own training-task accept gate.
- **Model-capability axis, not just prompt tuning.** The spread between Claude Opus 5 (+8.33) and GPT-5.5 (+0.55) under identical loops suggests this is a real capability dimension, not an artifact of the protocol.

## Gotchas & tricks

- **Training-task leakage.** If training tasks overlap in style with held-out tasks, gated improvements will transfer and inflate the score. The benchmark's task curation is the main failure surface; the paper reports it was built with disjoint source pools.
- **Patch size / search budget matters.** A model that can propose 10 patches per round beats one that proposes 1. The benchmark fixes the search budget per model to control for this.
- **Accept gate is itself gameable.** A patched harness can tune itself to the training-task distribution, which is why held-out scoring is essential. Watch for "rising training, flat held-out" trajectories — they diagnose overfitting rather than real RSI.
- **Cross-domain transfer is often negative.** Patches that help SWE sometimes hurt Science, because they encode SWE-specific priors into the shared scaffold. Any claim of "general" improvement needs the cross-domain matrix, not just an average.
- **Related to (but distinct from) RSI-Galaxy and Multivac-RSI.** All three target RSI in 2026: RSI-Galaxy distills harness traces back into weights, Multivac-RSI unifies the loop across modalities. RSIBench's contribution is the *evaluation* protocol, not a new RSI method.

## Sources

- Paper: *RSIBench: Can AI Agents Improve Their Own Harnesses?* — Zhang, Cao, Gu, et al., UBC/Vector/Caltech/Google/… consortium, 2026 — [arXiv 2612.41450](https://arxiv.org/abs/2612.41450).
- Related: *RSI-Galaxy* — KlingAI Research, 2026 — [arXiv 2612.41368](https://arxiv.org/abs/2612.41368).
- Related: *Multivac-RSI* — Shanghai AI Lab, 2026 — [arXiv 2612.39353](https://arxiv.org/abs/2612.39353).
