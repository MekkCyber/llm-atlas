# Deep Research agents
*Depth — long-horizon research agents trained with RL in a simulated search environment, so rollouts stop depending on live web APIs.*

**TL;DR:** Training Deep Research agents with RL is bottlenecked by two things: each rollout makes many live-web search calls (expensive, rate-limited, nondeterministic), and building realistic research tasks beyond entity-based QA is hard. **DR-Anything** uses a Deep Research agent itself to generate grounded questions + verifiers from a document corpus, then builds a *local* search corpus by adding pages an agent would likely query. Rollouts run against the local corpus; verifiers close the RL loop. **DR-Tulu2-4B**, trained purely with RL on this pipeline, is SOTA on **9 of 10 open Deep Research benchmarks** and beats agents nearly 10× its size.

**Prereqs:** [rlvr](../post-training/rlvr.md)
**Related:** [grpo](../post-training/grpo.md), [rl-prompt-curation](../post-training/rl-prompt-curation.md), [partial-rollouts](../systems/partial-rollouts.md)

---

## What it is

Two artefacts that solve two decoupled problems:

- **DR-Anything** — a *data and environment generator*. A frozen Deep Research agent reads a document collection and emits `(question, verifier)` pairs grounded in the collection. A separate crawling pass adds the pages an agent would plausibly query during a rollout, so the agent's search tool can hit a *local index* instead of the live web.
- **DR-Tulu2-4B** — a pure-RL-trained 4B research agent produced using DR-Anything as its environment. Verifiers give sparse but reliable reward signals; GRPO-style updates do the rest.

## How it works

```
# Environment construction (once per domain)
tasks    = DR_agent.generate_tasks(corpus)        # (question, verifier) pairs
search_db = crawl_relevant_pages(corpus, tasks)   # local search index

# RL training
for step in range(N):
    task    = sample(tasks)
    rollout = policy.research(task, search_tool=search_db)
    reward  = task.verifier(rollout.answer)
    policy.update(rollout, reward)
```

Local search is the key systems-level move. It cuts per-rollout wall-clock substantially and removes the live-web nondeterminism that makes RL variance unmanageable.

Transfer to the live web is measured separately: trained agents are evaluated on real search, and performance holds — suggesting the local index is representative enough.

## Why it matters

- Fills the "where does the RL environment come from" gap for Deep Research. Prior work either used live search (expensive, slow) or hand-written toy environments (not representative).
- Pure RL from base (no SFT warm-up) at 4B scale producing SOTA is further evidence that a well-shaped environment beats raw scale.
- The DR-Anything pipeline is reusable: swap the document collection to get a domain-specialised agent (finance, biomed) without retraining the generator.

## Gotchas & tricks

- Local search is a static snapshot — questions whose answers depend on *fresh* information are out of scope. Keep an evaluation slice on live search to catch distribution shift.
- Verifier quality dominates the training signal; sloppy verifiers let the agent hack by rephrasing. The paper's verifiers are agent-generated, which is a quality bar to monitor.
- Rollout-cost reduction compounds with tricks from [partial-rollouts](../systems/partial-rollouts.md): if your framework supports resumable rollouts, DR-Anything's local search amplifies the win.
- The 4B SOTA headline assumes open Deep Research benchmarks only; closed frontier research agents are not in the comparison.

## Sources

- Paper: *Scaling Simulated Environments for Deep Research Agents (DR-Tulu 2)* — anonymous author list — arXiv 2612.02821.
