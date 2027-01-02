# webProgramBench
*Depth — execution-based benchmark that forces coding agents to reconstruct live web applications from scratch using only black-box interaction, then verifies interface, service, and persistence layers jointly.*

**TL;DR:** **webProgramBench** (Nanjing U., 2027) tests full-stack app reconstruction. An agent receives no source code — only the ability to interact with a running application. Grading runs the rebuilt app against 14,302 executable tests that cover frontend, backend, and data persistence together, so a plausible-looking frontend mock fails. Across 40 apps in six domains, no frontier model clears the 95% pass-rate threshold the authors define as near-complete reconstruction.

**Prereqs:** [README.md](./README.md), [agents/README.md](../agents/README.md)
**Related:** [humaneval.md](./humaneval.md), [livecodebench.md](./livecodebench.md), [codeforces-benchmark.md](./codeforces-benchmark.md)

---

## What it is

An agent-driven, black-box, cross-layer coding benchmark. The task: given a deployed web application, probe it through its UI and API surface, then build a clone that passes the same executable tests. The spec the agent reconstructs is implicit in the app's observable behavior.

## How it works

- **40 applications** across six domains (productivity, e-commerce, social, content, tools, education).
- **Black-box access only** — no repo, no architecture docs. The agent sees screens, responses, errors, and can do anything a user can.
- **14,302 executable tests** jointly verify the interface (UI elements, flows), service (API contracts, status codes), and persistence (CRUD, durability, query correctness) layers.
- **Pass-rate metric** per application; 95% marks "near-complete reconstruction."
- **Five frontier models** evaluated in the original paper; none reaches the 95% bar on any app.

The combined-layer grading is the design choice that makes the benchmark hard: many agents can scaffold a believable frontend, but the tests also check that state survives reloads, that cross-layer invariants hold, and that edge-case API behavior matches.

## Why it matters

A clean separation between function-level ("finish this snippet") and product-level ("rebuild this app") coding evaluation. The persistent gap from 95% is concentrated in cross-layer consistency — useful as an open ceiling that pushes agents toward long-horizon reasoning and reliable tool use rather than surface code generation.

## Gotchas & tricks

- Black-box probing strategies matter — the benchmark implicitly rewards agents that systematically explore rather than pattern-match on the first screens.
- Container/sandbox setup is non-trivial; test isolation between layers is the operational pain point.
- Reconstruction tasks can leak through training data if apps are well-known open-source projects; the authors select lesser-known real deployments to mitigate this.

## Sources

- webProgramBench: Can Coding Agents Reconstruct Live Applications from Scratch via Black-Box Interaction? — Zhang, Han, Liu, et al. (Nanjing U.), 2027 — [arXiv:2612.44359](https://arxiv.org/abs/2612.44359)
