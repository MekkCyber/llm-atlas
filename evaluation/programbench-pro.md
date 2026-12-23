# ProgramBench Pro
*Depth — end-to-end GUI-application reconstruction benchmark for coding agents.*

**TL;DR:** 37 mature real-world GUI applications. Each task requires an agent to reverse-engineer the target app through a black-box interface and independently rebuild it within eight hours. Verification uses an agentic frontend verifier (operates the app) plus deterministic backend scripts. Top of 21 model-effort configurations: 69.1; seven models score below 35 at best settings.

**Prereqs:** [evaluation/README](README.md)
**Related:** [agents/README](../agents/README.md), [livecodebench](livecodebench.md), [humaneval](humaneval.md)

---

## What it is

An episode-level agentic coding benchmark. Unlike SWE-bench (patch an existing repo) or HumanEval (one function), ProgramBench Pro requires shipping a *replacement* application — comparable behavior, comparable aesthetics, independent implementation, no access to source.

## How it works

Per task:

1. **Interface.** The agent sees only the running target app — can click, type, observe the DOM, inspect network traffic.
2. **Clock.** 8-hour wall-clock budget. Compute and token budgets are configurable (part of the model-effort dimension).
3. **Rebuild.** Agent writes a new codebase from scratch. Chosen tech stack is the agent's call.
4. **Verification.**
   - *Frontend*: an agentic verifier runs scenario scripts against the rebuilt app and scores behavior match.
   - *Backend*: deterministic test scripts over data flows, schemas, and endpoint responses.
5. **Score.** Composite over frontend + backend coverage per task; aggregate is mean across 37 tasks.

## Why it matters

- **Long-horizon pressure.** 8 hours of planning, exploration, and construction stresses memory, tool use, and self-correction in a way SWE-bench's bounded patches do not.
- **Spread at the frontier.** Top config at 69.1 vs seven models below 35 shows the benchmark discriminates — unusual at this stage of coding-agent evaluation.
- **Black-box setup** prevents source-code regurgitation; agents must reason from observed behavior.

## Gotchas & tricks

- **Evaluation agentic-verifier variance.** The frontend verifier is itself an agent; its own capability floor caps what it can measure. Paper documents verifier agreement with human raters.
- **Tech-stack lottery.** Allowing any stack means some tasks are easier for agents that pick the target's own stack. The composite scoring tries to smooth this but doesn't eliminate it.
- **Episode cost.** Each task is ~8h × agent compute; full benchmark runs are expensive — expect cost-matched comparisons to dominate reporting.
- Complements SWE-bench (small patches) and ProgramBench (per-file tasks), not a replacement.

## Sources

- Paper: *ProgramBench Pro: Can Coding Agents Rebuild Real-World GUI Applications?* — Shi, Chen, Jiang, Xie, Li, Jiang, Zhu, Yang, Zhang, Su, Gao, Chi, Wang, Zheng, Yang, Luo, Liu, Liu, Wang, Fan, He, Qian, Tian, Tu, Ji, Zhou, Yang, Yang, Xiao, Gao — THU/PKU/RUC/CUHK/SJTU/UIUC/Bristol/UCL/NTU/UNC/UCAS/Einsia.AI — 2026 — [arXiv:2612.33947](https://arxiv.org/abs/2612.33947)
