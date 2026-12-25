# WebsiteBench
*Depth — one specific benchmark, grounded in its source paper.*

**TL;DR:** A benchmark of 70 full-stack websites where an AI agent has up to 16 hours to explore a reference site in a browser and then write an offline replica. Scoring rewards both per-page response fidelity and interactive stateful workflows (login, forms, carts). On 8 frontier models, overall pass rates run 7.3%–26.1%, and injecting human exploration traces lifted one model from 2.8% to 9.8% — showing that *exploration*, not code generation, is the bigger bottleneck.

**Prereqs:** [../agents/README.md](../agents/README.md)
**Related:** [livecodebench.md](livecodebench.md), [codeforces-benchmark.md](codeforces-benchmark.md)

---

## What it is

The task: given access to a live reference website through a browser, build an offline replica that behaves the same way. The agent drives the browser (click, type, navigate), reads responses, and writes code. Time budget: 16 hours per site. The 70 sites cover a range of stacks and interaction patterns (static content, authenticated forms, multi-step workflows, stateful carts).

Two scoring axes:

- **Per-page response fidelity** — individual pages' HTTP/HTML outputs for scripted requests match the reference.
- **Interactive workflow** — multi-step stateful sequences (login → add to cart → checkout) produce the same end state.

Headline metric is overall pass rate; a per-workflow breakdown shows where interactive behavior lags.

---

## How it works

Each task provides the reference site URL, a scoring harness, and a standard tool set (browser automation, filesystem, shell). The agent is free to interleave exploration and coding however it wants, within the 16-hour budget. At evaluation time, the harness hits the agent's replica with a battery of scripted requests and interactive sequences and compares outputs.

An *oracle-exploration* variant hands the agent recorded human exploration traces instead of making it drive the browser itself, which isolates how much of the shortfall is exploration failure vs. coding failure.

---

## Why it matters

- **Long-horizon, high-stakes coding.** 16 hours per task is well past SWE-bench or LiveCodeBench; the agent must manage its own time, prioritize exploration vs. implementation, and stay on-task without a human in the loop.
- **Decomposable failure modes.** The paper flags three dominant modes — underexploration, failure to implement observed behavior, early stopping — each of which maps to a specific training-signal target.
- **Shifts the eval frontier** from "fix one issue" to "clone a live system," closer to real engineering-agent use cases.

## Gotchas & tricks

- **Score ceiling is not 100%** on many tasks — some interactive behaviors depend on live backend data, so even perfect clones can diverge.
- **Oracle vs. self-exploration gap** is the key diagnostic. If a model closes the gap once given traces, improving its *exploration* policy is the leverage point; if it doesn't, implementation fidelity is.
- **Compute cost.** 16 hours × 70 sites × many models is expensive. Budget-controlled variants (short time limits) exist but shift which failure modes dominate.

## Sources

- Paper: *WebsiteBench: Can AI Agents Rebuild Websites Through Browser Exploration?* — Zhang et al. (UBC / Vector / CMU consortium), 2026 — [arXiv:2612.39766](https://arxiv.org/abs/2612.39766).
