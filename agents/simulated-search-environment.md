# Simulated Search Environment (DR-Anything)
*Depth — co-designing deep-research tasks and local search corpora so long-horizon RL stops waiting on the live web.*

**TL;DR:** Long-horizon RL for deep-research agents is bottlenecked by per-rollout live-search latency and API cost. DR-Anything turns a document collection plus a small seed set into a *training-ready environment*: a Deep Research agent synthesises questions and verifiers grounded in the collection, and the local search corpus is iteratively expanded with web pages the agent is likely to query. Local retrieval replaces live search during RL, cutting per-rollout wait by 233× — and agents trained entirely in the simulator match ones trained against live search on three domains.

**Prereqs:** [../post-training/rlvr.md](../post-training/rlvr.md), [../post-training/rl-prompt-curation.md](../post-training/rl-prompt-curation.md)
**Related:** [../post-training/_rl.md](../post-training/_rl.md), [../case-studies/olmo-2.md](../case-studies/olmo-2.md)

---

## What it is

A framework for training deep-research agents without touching live search during rollouts. Rather than curating tasks separately and then paying search-API fees for every environment step, DR-Anything treats the *(tasks, environment)* pair as a joint artefact derived from a document collection the trainer controls.

## How it works

Given (a) a document collection and (b) a small seed set of questions:

1. **Task synthesis.** A Deep Research agent reads the collection and writes `(question, verifier)` pairs grounded in it — the verifier is a programmatic or text-match check the simulated environment can run with zero latency.
2. **Corpus expansion.** The agent is queried against a current local corpus and its issued search queries are logged; pages the agent *would* ask for are added to the corpus. This shapes the local retrieval distribution to match the agent's own query distribution.
3. **Training loop.** RL rollouts (GRPO/PPO-style, with RLVR-style verifier rewards) run entirely against the local corpus. Because retrieval is a local index lookup, per-rollout wait drops by ~233×, and training throughput scales with GPU count instead of API quota.

The claim is *no sim-to-real gap*: agents trained in the local sim match agents trained against live search when evaluated on live search.

## Why it matters

Deep-research agents had been stuck on tiny effective RL batch sizes because the environment was a cost centre. DR-Anything is the "automate the environment" moment for search agents — same template that unlocked coding agents. The resulting DR-Tulu2-4B beats specialised agents ~10× its size and matches generalist models ~100× its size on 9 of 10 benchmarks, across general web, finance, and science.

## Gotchas & tricks

- The local corpus must be expanded *along the agent's query distribution* — not once, or offline from a fixed seed — or the sim-to-real gap reopens.
- Verifiers are the load-bearing part: weak verifiers invite reward hacking (see [../post-training/_rl.md](../post-training/_rl.md) on verifier-only RL failure modes).
- Portability across domains (general / finance / science) requires per-domain seed collections; the recipe is general but the seeds are not shared.

## Sources

- Paper: *DR Tulu 2: Scaling Simulated Environments for Deep Research Agents* — Chen et al., 2026 — [arXiv:2612.02821](https://arxiv.org/abs/2612.02821)
- Code: https://github.com/allenai/dr-tulu2
- Blog: https://allenai.org/blog/dr-tulu2
