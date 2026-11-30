# OS-Omni

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A live benchmark + execution environment for **generalist computer-using agents**, covering Windows, Ubuntu, macOS, iOS, Android, and the web, including workflows that span a desktop and a phone. v1 ships with 300 tasks, reproducible setups, platform-specific adapters, and system-state evaluators (not output-string matching). Headline result: **Claude Opus 5.5 reaches 68.5%** average success vs **77.3% for humans**, with the largest gap on iOS and macOS.

**Prereqs:** [../agents/_computer-use-benchmarks.md](../agents/_computer-use-benchmarks.md)
**Related:** [../agents/README.md](../agents/README.md)

---

## What it is

Existing computer-use benchmarks are single-platform (OSWorld = Ubuntu, AndroidWorld = Android) or browser-only (WebArena). OS-Omni's contribution is **cross-platform coverage in one benchmark**, with 12 of its 300 initial tasks spanning two devices (a desktop and a phone) as a single workflow — e.g. "take the Google Calendar event on the Mac, share it to the iPhone, confirm the notification is dismissed."

Each task has:

- **Reproducible initial state.** A VM / emulator snapshot with pre-installed apps and seeded data.
- **Platform-specific adapter.** Translates generic click/type/scroll actions to the OS's accessibility or input API.
- **Final-state evaluator.** Inspects files, app state, or UI accessibility trees; returns pass/fail.

## How it works

1. The harness spins up one or more VM/emulator instances per task.
2. The agent receives the task prompt and starts issuing actions (screenshot → think → act loop).
3. For cross-device tasks, both devices are visible in the agent's observation space; the agent must decide which to act on.
4. After a step budget, the harness evaluates final system state.

Humans take **67.5 steps per task** on average — much longer than OSWorld's ~15 — because the benchmark was explicitly designed for long-horizon workflows.

## Why it matters

Three empirical findings reset expectations for computer-using agents:

- **Opus 5.5 at 68.5% vs humans at 77.3%** — a real 8.8-point gap, smaller than prior single-OS gaps but on a harder benchmark.
- **Linux near-human; iOS and macOS >25 points behind.** Current agent training data is Linux-heavy; mobile and macOS are the frontier.
- **Long-horizon workflows expose planning failures.** Agents that score well on short tasks regress sharply when steps > 30.

Expect OS-Omni to become the standard reference for 2026–27 frontier model releases announcing "computer-use" capabilities.

## Gotchas & tricks

- **Live benchmark drift.** OS updates, app updates, and website updates all perturb task behavior. The paper's "v1 300 tasks" is a frozen snapshot; a running leaderboard would need pinning.
- **Evaluator fragility.** State-based evaluators are strict: a task passing by a different route can be marked failed if the final state doesn't match exactly. Partial-credit variants are worth the complexity.
- **Cross-device tasks are expensive to run.** Two VMs plus a bridge takes minutes per task. Most reported numbers so far come from the single-device subset.
- **Step budget matters a lot.** Agents that are given more steps improve monotonically; be explicit about the budget when comparing numbers.
- **No training data.** OS-Omni is evaluation-only; the public tasks must not be used for agent post-training to keep the benchmark unpolluted.

## Sources

- Paper: *OS-Omni: Benchmarking Generalist Computer-Using Agents on Long-Horizon Workflows Across Platforms* — Shen et al., UMich / Touchstone AI, 2026 — [arXiv:2611.34232](https://arxiv.org/abs/2611.34232).
- Related: *OSWorld* — Xie et al., 2024 — single-OS predecessor.
