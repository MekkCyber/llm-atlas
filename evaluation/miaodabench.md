# MiaodaBench
*Depth — two-axis (usability × aesthetics) benchmark for end-to-end application construction.*

**TL;DR:** 184 real anonymized user requests from a production no-code platform become an agentic app-build benchmark across five categories (web apps, tools, games, mini programs, mobile apps). Each task is scored on usability (operate the deployed app in a browser) *and* aesthetics (nine-dimension rubric). Across nine frontier models, usability and aesthetics crown different leaders — no single winner.

**Prereqs:** [evaluation/README](README.md)
**Related:** [agents/README](../agents/README.md)

---

## What it is

An agentic coding benchmark grounded in real user requests. The novelty is the *dual-axis* scoring: decoupling "does the app work" from "does the app look right" — treating product quality as a first-class evaluation dimension.

## How it works

Per task:

1. **Prompt.** A real anonymized user request from a no-code platform (e.g., "build me a Pomodoro timer with history").
2. **Agent builds the app.** End-to-end, multi-file, deployed.
3. **Usability score.** Scripted agent interactions operate the deployed app: does each advertised feature work?
4. **Aesthetics score.** A judge model grades the UI against a 9-dimension rubric (layout, color, typography, hierarchy, spacing, affordance, consistency, responsiveness, polish).
5. **Report both axes separately** — no single composite number, so the benchmark exposes axis-level tradeoffs.

## Why it matters

- **Product quality matters.** SWE-bench, HumanEval, and LiveCodeBench measure code correctness; none of them measure whether a built application is *usable* or *looks right*. Those are the dimensions real users care about.
- **Different leaders per axis.** The headline finding: on nine frontier models, usability and aesthetics have different winners. This argues against single-number leaderboards for agentic coding.
- **Difficulty-driven spread.** The paper reports that task difficulty, not application category, explains most variance — so growing the benchmark means adding harder tasks, not more categories.

## Gotchas & tricks

- **Aesthetics judging drift.** 9-dim rubric judged by a model is subject to judge-model bias and version drift. Human-correlation reporting is essential; the paper includes it.
- **Platform-flavor bias.** Tasks come from one no-code platform's users; the distribution may skew toward that platform's typical use cases.
- **Deployment harness** matters: the usability scorer can only operate apps the harness understands (web + mini-programs + mobile emulators). Native-only apps are out of scope.
- Complements but does not replace code-level benchmarks; both axes together are needed for product-grade assessment.

## Sources

- Paper: *MiaodaBench: Benchmarking End-to-End Application Construction* — Wang, Luo, Zhang, Li, Liu, Su, Zhang, Tian, Dai, Li, Ju, Tang, Peng, Zhu, Wu — Baidu Inc. / Beijing Institute of Technology — 2026 — [arXiv:2612.32326](https://arxiv.org/abs/2612.32326)
