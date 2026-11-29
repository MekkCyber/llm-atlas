# OS-Omni
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A live, multi-OS computer-using-agent (CUA) benchmark that grades agents on *end-to-end user goals* rather than isolated GUI clicks. 300 v1 tasks across Windows, Ubuntu, macOS, iOS, Android, and Web, including 12 cross-platform workflows that require the agent to hop devices mid-task. Best model at launch reaches 68.5% success against a 77.3% human reference.

**Prereqs:** [mmlu](mmlu.md)
**Related:** [ifeval](ifeval.md)

---

## What it is

A benchmark harness + task suite for computer-using agents — the class of systems that drive a real desktop / mobile OS by taking screenshots, clicking, typing, and reading the screen. Unlike click-level benchmarks (Mind2Web, VisualWebArena) and single-OS task suites (OSWorld, AndroidWorld), OS-Omni:

1. Runs tasks on **six real operating systems** in parallel.
2. Grades the **user-visible outcome** ("the expense report was filed"), not the sequence of actions taken.
3. Includes **cross-platform workflows** — e.g. "scan this receipt on your phone and attach it to the draft email on your laptop" — which existing benchmarks don't test.

## How it works

Tasks are authored as goal statements with a verification script that reads the final OS state (file system, open documents, sent messages, DB rows via a mocked service, etc.) and returns a graded score. The agent is scored on terminal success + several process metrics (steps taken, idle time, error recovery). Cross-platform tasks use a coordination layer that lets the agent move state between emulated devices.

The v1 release has 300 tasks across 24 application categories and 12 cross-platform workflows. Human references were collected on the same harness, so the 77.3% ceiling isn't a theoretical maximum — it's what human workers achieved under the same time limits.

## Why it matters

Frontier labs ship CUAs (Anthropic computer-use, OpenAI Operator, Google Project Mariner) and need a yardstick that measures real work, not GUI-click accuracy. OS-Omni is the first benchmark to explicitly stress *handoff* skills — the thing that distinguishes a personal-assistant agent from a macro player — and to do so across the actual OS fleet users have, not just one Linux VM.

## Gotchas & tricks

- **Live benchmark, scores drift.** Apps update, UIs change — task scripts are maintained, so results published months apart aren't directly comparable without the task-set version.
- **Headless variants are easier.** Human reference was on real GUIs; agents with privileged APIs (filesystem access, programmatic email) can cheese individual tasks. The authors publish a "GUI-only" split.
- **iOS and macOS gap is the hardest.** Accessibility APIs on Apple OSes differ most from Linux/Web, and most pretraining data covers Linux/Web more.

## Sources

- Paper: *OS-Omni: Benchmarking Generalist Computer-Using Agents on Long-Horizon Workflows Across Platforms* — Shen et al., 2026 — [arXiv:2611.34232](https://arxiv.org/abs/2611.34232).
- Related benchmarks: *OSWorld* (Linux), *AndroidWorld* (Android), *VisualWebArena* (Web).
