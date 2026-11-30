# Computer-Use Benchmarks

*Taxonomy — evaluation suites for agents that act through a graphical computer interface (click, type, scroll) on a real or emulated OS.*

**TL;DR:** A computer-use benchmark exposes an agent to a desktop or phone environment, gives it a natural-language task, and scores the final **system state**. The modern split is between **single-OS sandboxes** (OSWorld, WindowsAgentArena) that provide deep per-OS fidelity, **browser-only harnesses** (WebArena, VisualWebArena, VWA) that are cheap to run at scale but miss native-app tasks, and **cross-platform suites** (OS-Omni, 2026) that span desktop + mobile and include workflows that span devices. Choose by whether your agent will ship into a single-OS product or a general assistant.

**Related taxonomies:** [../evaluation/README.md](../evaluation/README.md) — benchmark design in general.
**Depth files covered here:** (none yet; OS-Omni lives under `evaluation/` — see [../evaluation/os-omni.md](../evaluation/os-omni.md).)

---

## The problem

Agent benchmarks for reasoning (SWE-bench, HumanEval) score output text. Computer-use benchmarks must score **effects** — "did the file get saved", "is the slack message visible", "is the setting toggled" — which requires running the agent inside a reproducible execution environment. Three sub-problems: (1) provisioning the environment, (2) authoring tasks whose success criteria can be checked automatically, (3) keeping the evaluation stable as OS versions / apps update.

## The shared pattern

All variants have:

1. **An environment layer.** A virtual machine or emulator per OS; an API that exposes screen capture and input injection.
2. **A task spec.** Natural-language instruction + initial state + evaluator function.
3. **An evaluator.** Inspects final filesystem / app state and returns pass/fail (sometimes partial credit).
4. **A leaderboard harness.** Runs many agents on the same tasks under matched settings.

## Variants

| Benchmark | Platforms | Tasks | Evaluator | Notes |
| --- | --- | --- | --- | --- |
| MiniWoB++ | Browser (synthetic) | ~100 | DOM state | Toy; near-saturated. |
| WebArena / VWA | Browser (real sites) | 812 | URL + DOM state | The web-only standard. |
| OSWorld | Ubuntu desktop | 369 | File / process state | Deep single-OS reference. |
| WindowsAgentArena | Windows | ~150 | App state | Windows counterpart. |
| AndroidWorld | Android | 116 | App state | Mobile-only. |
| OS-Omni (2026) | Windows / Ubuntu / macOS / iOS / Android / web | 300 | System state | Cross-platform + cross-device workflows. |

## How to choose

- **Browser-only product:** WebArena / VisualWebArena. Cheap to run, broad site coverage.
- **Linux-only agent (devops, coding):** OSWorld. Mature evaluator, well-understood weaknesses.
- **Mobile-only agent:** AndroidWorld.
- **General assistant that spans devices:** [OS-Omni](../evaluation/os-omni.md). The only one with cross-device workflows.
- **Need stable numbers for publication:** stick to what prior work used — OSWorld numbers dominate the literature through 2025.

## Adjacent but distinct

- **Tool-use benchmarks (BFCL, ToolBench)** — score whether the agent picks and formats the right function call, not downstream effect.
- **Code-agent benchmarks (SWE-bench)** — scores code patches, not GUI state.
- **Deep-research benchmarks (DRBench Pro, GAIA)** — score the knowledge content of produced reports.

## Sources

- Paper: *WebArena* — Zhou et al., 2023.
- Paper: *OSWorld* — Xie et al., 2024.
- Paper: *OS-Omni* — Shen et al., UMich / Touchstone AI, 2026 — [arXiv:2611.34232](https://arxiv.org/abs/2611.34232).
