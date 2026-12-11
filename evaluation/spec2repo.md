# Spec2Repo
*Depth — a 150-task, 5-language, 1962-capability benchmark for repo-level coding-agent generation.*

**TL;DR:** Spec2Repo asks a coding agent to generate an **entire repository from scratch** given only a natural-language behavioral specification and an empty workspace. 150 tasks, 5 programming languages, 16,597 test cases grouped into 1,962 *capabilities* that partition the acceptance criteria. Headline finding: the best frontier model passes **73.2% of capabilities but only fully resolves 8.7% of problems**.

**Prereqs:** [README](./README.md), [humaneval](./humaneval.md), [livecodebench](./livecodebench.md)
**Related:** [codeforces-benchmark](./codeforces-benchmark.md)

---

## What it is

A **repo-level**, **spec-driven** coding-agent benchmark. Unlike SWE-Bench (patch an existing repo) or HumanEval / LiveCodeBench (single-function problems), Spec2Repo starts from an empty workspace and a plain-English spec and asks: can the agent build a working repository?

## How it works

- **150 tasks** across **5 languages** (Python, Go, TypeScript, Java, Rust mix — the exact list tracked in the paper).
- **Behavioral specifications** are written in natural language; they describe what the software should *do*, not how. No skeleton code is provided.
- **Capability-level evaluation.** Each task's acceptance criteria are decomposed into *capabilities* — 1,962 total across 150 tasks, ~13 per task. Capabilities group related test cases (e.g. "the CLI accepts --verbose", "the parser handles empty input"). Capabilities pass if all their tests pass.
- **Two agent scaffolds** evaluated: a baseline direct-execution scaffold and a richer plan-then-execute scaffold.
- **Six frontier models** tested across both scaffolds.

### Headline numbers

- Best model: **73.2%** of capabilities pass; **8.7%** of problems fully resolve.
- Dominant failure mode: 1–2 missing behaviors **at component boundaries** — the code exists and is called, it just has a bug at the handoff.
- **Co-hallucination of tests and code.** The agent writes unit tests from the same misreading of the spec as the implementation, so tests pass vacuously and the agent believes it is done.

## Why it matters

- Directly refutes the "coding agents are nearly done" story: integration and boundary handling, not isolated function-level coding, are the bottleneck.
- Self-generated unit tests as a verification signal are **unreliable by construction** — if the spec is misread, the misread is baked into both.
- Capability-level scoring preserves partial credit, which lets you track progress over time at a finer grain than binary problem resolution.

## Gotchas & tricks

- Capability-level scores look optimistic (73%+) and problem-level scores look dire (<10%); both are real. Choose which to quote based on the question — "can the agent make progress?" vs. "can the agent deliver?".
- Grading is tied to the test harness; flaky tests can look like agent failures.
- Only 5 languages — language generalization isn't directly measured.

## Sources

- Paper: *Spec2Repo: Benchmarking Coding Agents on Software Generation from Behavioral Specifications* — Xiao et al. (47 authors), 2026 — [arXiv:2612.13254](https://arxiv.org/abs/2612.13254)
