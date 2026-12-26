# Recursive Self-Improvement for Agents

*Taxonomy — ways an agent system edits itself to perform better on held-out tasks.*

**TL;DR:** "Recursive self-improvement" (RSI) in 2026 names a family of concrete engineering techniques — not the sci-fi scenario. They split cleanly along what the agent is allowed to change: its **weights**, its **harness** (prompts, tools, memory, orchestration code), or both in a loop. The current wave of papers mostly isolates **harness-RSI** with weights frozen so the generalization signal is unambiguous.

**Related taxonomies:** [_post-training](../post-training/_post-training.md) — weight-level self-improvement lives there.
**Depth files covered here:** *(none yet; benchmark pages like [rsibench](rsibench.md) describe one instance each)*

---

## The problem

An agent that is good at today's task is only valuable if it is also good at tomorrow's. Hand-written harnesses age badly (new MCP servers, new tool signatures, new failure modes), and the best current harness for one task is rarely the best for another. RSI asks: can the agent itself close that gap, without a human in the loop?

A clean RSI protocol holds something fixed so the loop terminates and is measurable — typically weights. The thing that gets to change is the **harness**: prompts, planning/CoT scaffolding, tool wrappers, memory, context compaction. Progress on harness-RSI is a lower bound on what's possible before weight-RSI even starts.

---

## The shared pattern

Every RSI system has four parts:

1. **A frozen core** — usually the model weights; sometimes a sandbox / execution gate.
2. **A mutable surface** — what the agent is allowed to edit (prompts, tools, orchestration code, or weights).
3. **A proposal mechanism** — evolutionary search, LLM-written patches, or a mix.
4. **A scoring + generalization split** — train-side tasks drive edits; a held-out suite measures whether the gains transfer.

The failure mode shared by all is **overfitting to the proposal set**: a harness that passes every training task while regressing on held-out ones. Every serious RSI paper tries to control for this.

---

## Variants

| System | What it edits | What proposes edits | What's held fixed | When it wins |
| --- | --- | --- | --- | --- |
| [rsibench](rsibench.md) | Harness (prompts, tools, memory, orchestration) | The frontier model being evaluated, proposing Python patches | Model weights, held-out eval suite | You want to **score** whether a model can improve its own scaffolding; not a method, a benchmark. |
| Multivac-RSI *(no depth file yet)* | Evolutionary-algorithm composition + execution surface | Self-rewriting Unified Loop | A Unified Gate (sandboxed execution across CPUs/GPUs/KVM/sims) | You need an infrastructure substrate to run RSI across many modalities and devices. |
| RSI-Galaxy *(no depth file yet)* | Harness per task, then *distilled back into weights* | Evolutionary harness search over 10k+ MCP tasks | Base weights during Stage 1/2; mutated in Stage 3 via SFT | You want test-time harness gains **internalized** so inference doesn't need the big harness. |

## How to choose

- **Measuring vs doing.** Start with RSIBench to characterize a model's harness-RSI ability before building infrastructure around the model. A model that doesn't move RSIBench is unlikely to benefit from Multivac- or Galaxy-style pipelines.
- **Scope vs scale.** Multivac-RSI's Loop/Gate split targets *generality* (any modality, any device). RSI-Galaxy targets *scale* (10k+ tasks, open-source MCP coverage) and closes the loop with weights.
- **Internalize when inference is the budget.** If your production budget is dominated by per-call harness overhead, Galaxy-style weight distillation of the successful harness traces is the move. If per-call compute is cheap and task shift is fast, keep the lift in the harness and leave weights alone.

---

## Adjacent but distinct

- **[rejection-sampling](../post-training/rejection-sampling.md)** — a specific proposal-and-filter loop that overlaps with RSI-Galaxy's Stage 3, but is used outside RSI pipelines too.
- **[GRPO](../post-training/grpo.md)** / **[RLVR](../post-training/rlvr.md)** — weight-level self-improvement via reward. Complementary to harness-RSI; the two can be composed but typically are not in the same run.
- **Chain-of-Thought self-refinement** — the single-turn prompting trick of asking the model to critique its own output. One iteration, no persistence, no benchmark separation. Not RSI in the sense used here.

---

## Sources

- Paper: *RSIBench: Can AI Agents Improve Their Own Harnesses?* — Zhang et al., 2026, [arXiv 2612.41450](https://arxiv.org/abs/2612.41450).
- Paper: *Multivac-RSI: Enabling General Recursive Self-Improvement with a Unified Loop and Gate* — Chen et al., Shanghai AI Lab / SJTU / Fudan, 2026, [arXiv 2612.39353](https://arxiv.org/abs/2612.39353).
- Paper: *RSI-Galaxy: Evolve, Scale and Internalize Harness for General Agents* — Liu et al., KlingAI Research, 2026, [arXiv 2612.41368](https://arxiv.org/abs/2612.41368).
