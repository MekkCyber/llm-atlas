# Rubric-Guided Harness Evolution (RHE)
*Depth — evolve an agent's harness, not its weights, using behavioral rubrics as an interface.*

**TL;DR:** RHE improves LLM agents by editing the harness (context, tools, memory, orchestration) rather than updating weights. Behavioral rubrics act as an implementation-agnostic interface between execution evidence (what went wrong) and harness modifications (what to change). A hierarchical experience memory links evidence → rubric → past-impl so lessons transfer across tasks and backbones.

**Prereqs:** [agents/README](README.md)
**Related:** [_post-training](../post-training/_post-training.md)

---

## What it is

A harness-evolution framework that treats "how the agent is scaffolded" as the search space. Instead of fine-tuning the model, RHE searches over harness implementations (prompts, tool specs, memory structures, loop logic) and keeps the modifications that best satisfy a set of *behavioral rubrics*.

## How it works

Three layers:

1. **Rubrics.** Short declarative statements of desired agent behavior, e.g. *"after a failed test, re-run the test with verbose logging before proposing a fix."* Rubrics describe *what* the harness should do, not *how*.
2. **Evidence.** Execution traces from past rollouts are tagged with which rubrics they satisfied and which they violated. Violations drive the search.
3. **Hierarchical experience memory.** Stores `(rubric, evidence, past_harness_impl)` triples at multiple levels of abstraction. On a new task, retrieve similar failures, surface the rubrics they map to, and propose harness edits grounded in reusable past implementations.

Each evolution round: evaluate current harness → extract failure evidence → match to rubrics → propose + verify harness modifications → commit if gains hold.

## Why it matters

- Decouples *what-went-wrong* from *what-to-change*, letting rubrics discovered on one benchmark transfer to another.
- Weight-free: cheaper than RL, portable across backbone models.
- Reports gains over existing harness-evolution and experience-based methods on SWE-bench Verified and AppWorld across three backbones. Rubrics discovered on SWE-bench Verified transfer to AppWorld — evidence the abstraction is not benchmark-specific.

## Gotchas & tricks

- **Rubric quality** is load-bearing. Vague rubrics ("be smarter") don't drive edits; concrete behavioral rubrics do.
- **Memory bloat.** Hierarchical indexing matters: retrieving the wrong past impl can cause regressions. Paper's defaults for hierarchy depth are not trivial to tune.
- **Weight-editing ceiling.** The approach is repair, not learning — like other weight-editing / harness-tuning methods it cannot acquire genuinely new skills that require the base model's knowledge to expand.
- Transfer between very different domains (SWE-bench → AppWorld works; code → math unexplored in paper).

## Sources

- Paper: *From Failures to Evolution: Behavioral Rubrics for Self-Evolving Agent Harnesses* — Fang, Ye, Zhu, Ding, Wang, Chen, Lin — 2026 — [arXiv:2612.33053](https://arxiv.org/abs/2612.33053)
