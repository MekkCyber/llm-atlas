# 3DGameAgentBench

*Depth — a longitudinal coding-agent benchmark that re-tests every earlier feature on every new build.*

**TL;DR:** Coding-agent benchmarks typically score one-shot "NL → code." 3DGameAgentBench instead follows **65 browser-based 3D games through 529 user requests** and tests each saved build against the *whole* request history. Adding replay tests changes the ranking: **the top two of 25 agent configurations swap places**, and **25 of 53 builds** that passed every final-turn test **failed at least one earlier test** — a ~47% silent-regression rate that single-turn benchmarks never surface.

**Prereqs:** [agents/README.md](../agents/README.md)
**Related:** [evaluation/README.md](README.md), [humaneval](humaneval.md), [livecodebench](livecodebench.md)

---

## What it is

A benchmark that treats a coding agent as a long-running maintainer, not a one-shot producer. The protocol:

1. Pick an initial game request. The agent ships build #1.
2. Issue the next feature request. The agent ships build #2.
3. Repeat until the game accumulates several requests (average ≈ 8 per game across 65 games).
4. On every build, run **replay tests** for *every request so far* — not only the latest.

The score is a function of (a) delivered games (final build satisfies the latest request) and (b) replay pass rate across the full history.

---

## How it works

### Scale

- **65 browser-based 3D games.**
- **529 user requests** total — an average of about 8 request turns per game.
- **25 agent configurations** evaluated (model × harness variants).

### What a replay test is

A replay test is the request's acceptance check as it was originally written. On build $k$, every request $1..k$ is re-run as a test. The browser automation is the same for all of them — cheap to add.

### The two metrics

- **Delivered games** — did build $k$ pass the test for request $k$? (what single-turn benchmarks measure.)
- **Replay score** — fraction of request-build pairs $(r_j, b_k)$ with $j \le k$ where the test still passes.

Regression = delivered test passes but a prior replay test fails.

### Headline numbers

- Among 25 configurations, the **top two swap places** when replay tests are added — the configuration that ships the most features is not the one that preserves them.
- **53 builds pass every final-turn test; 25 of those (47%) silently broke at least one earlier feature.**

## Why it matters

- **Changes the ranking.** If the two top-ranked agents swap, every production selection decision made on single-turn scores is suspect.
- **Measures the cost center that production actually pays.** Shipped features that break what used to work are the real failure mode once an agent is deployed.
- **Cheap to extend.** Replay tests are free marginal cost on any scenario-driven benchmark; the structural lesson transfers beyond 3D games.

## Gotchas & tricks

- **"Delivered" vs "replayed" needs to be reported separately.** Bundling them into one score hides the regression signal the benchmark is trying to surface.
- **Browser flakiness contaminates replay results.** Replay suites run a large multiplicative number of tests; a 1% flakiness rate matters more than in one-shot settings. Need robust retries + deterministic RNG seeding.
- **The 529 requests are the upper bound on signal.** With richer per-game trajectories, the regression rate will sharpen; with poorer ones, it will be noisier.
- **Not a measure of game quality.** Replay passes test authored acceptance behavior, not "is this a good game." A benchmark separate from aesthetic/UX quality.

## Sources

- Paper: *3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements* — Xiao et al., 2026 (CUHK / Yale / NJU / UMich / Tsinghua / CMU / Columbia / Duke / Tencent et al.), [arXiv 2612.41291](https://arxiv.org/abs/2612.41291).
