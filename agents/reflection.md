# Reflection
*Depth — the agent pattern where a model critiques and revises its own output across stages.*

**TL;DR:** Reflection is an agent idiom: run the model once to produce a candidate output, run it again (or several times) to critique that output, then run it a final time to revise. It improves reliability on reasoning, coding, and tool-use tasks at the cost of multiplying inference calls per task. Most production reflection programs look the same: *generate → critique → revise → optionally iterate until a verifier is satisfied.* Its systems cost has recently become a serving-systems problem in its own right (see TurboReflect, 2026).

**Prereqs:** [README](README.md)
**Related:** [../post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md), [../inference/README.md](../inference/README.md), [../safety/cot-monitoring.md](../safety/cot-monitoring.md)

---

## What it is

A reflection program is a small, fixed pipeline of model calls that share a goal:

```
output_0 = model(generate_prompt, task)
critique = model(critique_prompt, task, output_0)
output_1 = model(revise_prompt, task, output_0, critique)
# optionally: repeat critique/revise until a stop condition
```

The stop condition can be a fixed iteration budget, a verifier (unit tests pass, answer matches), or a judge model's approval. Reflexion-style setups add an explicit memory of past critiques across tasks.

Reflection is distinct from [long-CoT](../post-training/reasoning/long-cot-rl.md): long-CoT is one long generation with self-correction inside the trace; reflection is multiple separate generations with structured critique turns in between.

## How it works

### Shapes that show up

- **Self-critique.** Same model critiques and revises. Cheapest; most common.
- **Judge-and-revise.** A separate model (often stronger or specialized) produces the critique; the original model revises. Breaks self-bias but doubles model residency.
- **Verifier-gated iteration.** Keep iterating until an external verifier passes (unit tests, type check, math-answer match). Caps the length of the reflection chain on correctness, not on step count.
- **Memory-augmented (Reflexion-like).** Keep a cross-task memory of critique patterns and inject into future generations.

### Cost structure

Reflection multiplies both prefill and decode cost. Naive serving reprocesses the full task + prior outputs at each stage, which is wasteful: the context across stages is highly repetitive. Modern serving optimizations treat the reflection program as a single unit:

- **Context reuse.** Share KV / prefix cache across stages instead of rebuilding.
- **Prefill–decode disaggregation.** Different stages have different prefill vs decode mixes (the critique stage is prefill-heavy, the revise stage decode-heavy).
- **Adaptive speculative drafts.** Set draft length per stage from measured verification cost rather than using a static draft size.

TurboReflect (UNSW, 2026) reports up to 3.1× cost and 5.2× decode-latency reduction over vLLM on LongBench-Internal using these ideas, training-free.

## Why it matters

- **Reliability with no training.** Reflection raises task success on reasoning, code generation and tool-use tasks from a fixed model without changing weights.
- **Primary cost knob in production agents.** Reflection determines the gap between "one-shot agent" and "k-shot agent" cost; it is the most direct way to spend more compute on quality.
- **Reward-signal source for training.** Critique traces can themselves be used as training signal (SFT on good revisions, RL with the verifier) — but doing so changes the semantics (see gotchas).

## Gotchas & tricks

- **Self-critique can lock in errors.** When the model's generation prior is wrong, its critique prior often agrees with it. Judge-and-revise or verifier-gated iteration resists this; pure self-critique sometimes makes outputs *worse*.
- **Serving reflection stages independently wastes a lot.** Treat the program as one unit; share state. This is the whole systems story in TurboReflect.
- **Long reflection chains approximate long CoT with worse locality.** If you are iterating many times, consider whether a longer single CoT with a trained short-stopping policy is cheaper.
- **Training on your own revisions amplifies style, not reasoning.** SFT on revised outputs often teaches the surface pattern of correction, not the capability that produced it; pair with a verifier if possible.
- **Benchmark honestly.** Reflection numbers should state the serving system and the iteration budget. A 3× cost reduction from better serving (TurboReflect) is a different claim from a 3× reduction from fewer iterations.

## Sources

- Paper: *TurboReflect: Infrastructure Optimization for Efficient Agentic Reflection* — An, Zhang et al., UNSW Sydney, 2026 — [arXiv:2612.27680](https://arxiv.org/abs/2612.27680). Treats reflection as a serving unit; reports 3.1× cost / 5.2× decode-latency reduction over vLLM.
- Paper: *Reflexion: Language Agents with Verbal Reinforcement Learning* — Shinn et al., 2023 — the memory-augmented reflection pattern.
- Paper: *Self-Refine: Iterative Refinement with Self-Feedback* — Madaan et al., 2023 — the self-critique pattern.
