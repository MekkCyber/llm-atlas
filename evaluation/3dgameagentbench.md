# 3DGameAgentBench
*Depth — a multi-turn coding-agent benchmark that scores regression on earlier requirements, not just the final snapshot.*

**TL;DR:** 65 browser-playable 3D games assembled from 529 realistic user requests delivered in a multi-turn stream (add / revise / withdraw features). After every turn, the harness replays tests for *all prior turns* — a build only counts as "passed at turn t" if every earlier turn's tests also still pass. Across 25 agent configurations and 1,525 builds, the top two agents on final-turn-only scoring **swap places** under the stricter metric. Of 53 configs that passed every final-turn test, 25 failed at least one earlier test.

**Prereqs:** [../agents/README.md](../agents/README.md)
**Related:** [livecodebench](livecodebench.md), [humaneval](humaneval.md), [ifeval](ifeval.md)

---

## What it is

A benchmark for coding agents that captures a specific failure mode that most agent evals miss: **silent regression of earlier functionality** as users iterate on requirements.

Each game in the benchmark is defined by a multi-turn sequence of user requests (natural language), each labeled as an **add**, **revise**, or **withdraw** of a feature. Each turn has its own set of automated tests.

The scoring protocol replays *all prior-turn tests* at every turn, so passing at turn $t$ requires the build to still satisfy every requirement from turns $1 \ldots t-1$ that is still in scope (withdrawn requirements are dropped from the replay).

## How it works

### Benchmark structure

- **65 games**, browser-playable (HTML + JS + WebGL) so tests can run in a headless browser.
- **529 requests total** across the games (mean ~8 turns per game).
- **Three request types**: `add` (introduces a feature), `revise` (changes an existing feature), `withdraw` (removes a feature; drops its tests from the replay).
- **Tests per turn**: automated, binary pass/fail; a mix of visual regression, event-driven interaction, and state assertions.

### The replay-tests-at-every-turn metric

$$
\text{pass}(t) = \bigwedge_{\tau \in \text{active}(t)} \text{test}_\tau(\text{build}_t)
$$

where $\text{active}(t)$ is the set of still-in-scope earlier turns. A silent regression (e.g., adding feature X at turn 5 inadvertently breaks feature 2) now **fails** turn 5 even though its own tests passed.

Final-turn-only scoring would miss this: the model only needs to make the latest change work.

### Reported results

- 25 agent configurations tested (various frontier models × scaffolds × tool access).
- 1,525 builds total across the configs.
- Under final-turn-only scoring, the ranking of agents has a clear top 2.
- Under replay-earlier scoring, **those top 2 swap places** — i.e., one of them was regressing silently but passing finals.
- Of 53 configs that passed every final-turn test across a game, **25 failed at least one earlier-turn test** (47% regression rate among "successful" configs).

## Why it matters

- **Final-turn pass rate is a misleading agent metric.** The benchmark empirically shows the ranking it produces inverts on a stricter, more realistic score.
- **Multi-turn is where real coding assistants live.** Users don't give a one-shot spec; they iterate. A benchmark that doesn't reproduce that is measuring the wrong thing for the deployment setting.
- **Pushes benchmark design toward *longitudinal* correctness.** Likely to influence the next generation of SWE / coding benchmarks (SWE-bench, LiveCodeBench).

## Gotchas & tricks

- **Test coverage per turn is the whole game.** Under-specified earlier tests let regressions slip through. The paper's tests were built with explicit coverage review.
- **Games are a convenient domain** (visual, interactive, event-driven) but also a specialized one — the regression-rate findings may not transfer identically to backend-service coding tasks. The *structure* of the metric (replay-all-active-tests) does transfer.
- **Withdraw requires honest test deletion.** A `withdraw` that drops a test should also prevent the agent from preserving the withdrawn feature. The benchmark treats "still has the withdrawn feature" as not-a-regression (feature removal is optional), but some agents optimize to keep removed features anyway, which can inflate or depress scores depending on how you interpret it.
- **Config space is large.** Scaffold × model × tool × prompt is not factored out; the paper's tables give deltas per axis but any reader wanting to pin "which part mattered" has to look carefully.
- **Builds are measured in binary pass/fail.** A build that almost passes a test gets no partial credit — some agents cluster near this boundary.

## Sources

- Paper: *3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements* — Xiao, Zhang, Wang, et al. (100+ author consortium), 2026 — [arXiv 2612.41291](https://arxiv.org/abs/2612.41291).
- Related: *SWE-bench* and *LiveCodeBench* — [livecodebench](livecodebench.md) — single-turn, task-level coding benchmarks that this one extends.
