# DejaVuBench
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A benchmark of **six ultra-long-horizon agent task suites** that separately tests two forms of agentic memory: **continual learning** (transferring useful priors across a long stream of different tasks) and **self-improvement** (improving on the same task across repeated attempts). Finds that current agent-memory mechanisms are unreliable at long horizons — success rates vary widely across random seeds, external memory reduces exploration cost without consistently improving success, and self-improvement depends heavily on base model capability and verifier feedback quality.

**Prereqs:** None.
**Related:** None (benchmark targets agentic systems generally).

---

## What it is

The agent-memory literature conflates two capabilities:

1. **Continual learning across tasks.** A memory that stores useful priors from solving task A and helps on later task B. Measured by success on a *stream* of related but distinct tasks.
2. **Self-improvement on one task.** A memory that lets the agent try task A repeatedly and do better each time. Measured by success curve on *repeated attempts* of the same task.

DejaVuBench constructs six task suites so each suite cleanly targets only one of these modes. A memory mechanism that works for continual learning should pass suites of type 1 and be neutral on type 2 (and vice versa).

## How it works

- **Six task suites** across domains (software engineering, research, tool use, etc.), each labeled by which memory mode it is designed to test.
- **Standardized memory interfaces.** Agents can be equipped with external memory (vector, graph, LLM-written notes) and attempt the suites with and without.
- **Seed replication.** Each configuration is run across many random seeds; variance across seeds is reported as a first-class metric (success-rate variance, not just the mean).

## Why it matters

The paper's findings:

- **Memory mechanisms are unreliable over long task streams.** Success rates across seeds vary widely — a single-seed result is not representative.
- **External memory reduces exploration cost but doesn't consistently improve success.** Agents reach the right actions faster but don't solve more tasks.
- **Self-improvement is not guaranteed.** Whether a memory-equipped agent improves on repeated attempts depends on (a) the base model's capability and (b) the verifier feedback it receives. Without strong verifier signal, extra attempts do not help.
- **A tough reset for the "give the agent a memory" wave.** Results are seed-dependent in ways prior evaluations hid by reporting single-run numbers. Future agent-memory benchmarks should report cross-seed variance by default.

## Gotchas & tricks

- **Seed variance is the headline.** When comparing two memory mechanisms on DejaVuBench, report mean *and* interquartile range across seeds — the paper's framing requires it.
- **Continual vs self-improvement separation matters.** A system that wins on continual suites and loses on self-improvement is still useful — don't average across both.
- **Verifier quality is a confound.** Self-improvement results are only comparable across settings with matched verifier feedback. Strong verifiers (unit tests, formal checkers) help more than weak ones (LM judges), independent of the memory mechanism.
- **Base model capability floor.** Memory does not rescue a weak base model on hard tasks. Pairing memory experiments with base-model ablations is necessary.

## Sources

- Paper: *DejaVuBench: Do Agents Learn from Experience over Ultra-Long Horizons?* — Alex Gronskiy, JP Vasseur, Besmira Nushi — NVIDIA, 2026 — [arXiv:2612.10884](https://arxiv.org/abs/2612.10884).
