# Simulated search environments for deep-research agents

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Deep-research agents (web browsing + multi-hop retrieval + synthesis) are gated by web-API latency and cost during RL training. **Simulate the web locally** on top of a fixed document corpus: a pipeline generates training questions, verifiers, and a local search index from a few seed topics. An agent trained **only in the sim** transfers to the live web with no on-live-web training and matches larger web-trained agents. Introduced as **DR-Anything / DR-Tulu 2** (2026); the 4B DR-Tulu2 reaches SOTA on 9/10 open deep-research benchmarks.

**Prereqs:** [rlvr](../post-training/rlvr.md), [rl-prompt-curation](../post-training/rl-prompt-curation.md)
**Related:** [code-harness-agents](code-harness-agents.md), [grpo](../post-training/grpo.md)

---

## What it is

Deep-research agents issue many search queries, click through many result pages, and compose answers across evidence. Training them with RL requires thousands of rollouts × many queries each × real network latency — expensive and rate-limited.

The simulated-search-environment pattern replaces the live web during RL with a **local, deterministic, fast search index built from a frozen document corpus**, with automatically-generated training questions and verifiers. The claim (validated empirically) is that policies trained in the sim generalize to the live web.

## How it works

Three automatic pipelines turn a corpus into a trainable environment.

### 1. Local search environment

Index a fixed corpus (Wikipedia + domain documents). Serve the agent's `search(query)` and `fetch(url)` calls from the index. All responses are deterministic and sub-millisecond.

### 2. Training-question generation

From a handful of seed topics, a teacher model writes **multi-hop questions** whose answers require chaining several documents in the corpus. The pipeline validates that the questions are answerable from the corpus (otherwise the verifier can't score them).

### 3. Automatic verifier

Each generated question is paired with a programmatic verifier that checks the agent's final answer against an extracted ground-truth. Verifiers are written in code and composed per question (see [rlvr](../post-training/rlvr.md)).

### RL loop

Standard GRPO over the agent's full trajectory:
```
for episode:
    q         = sample_generated_question()
    rollout   = agent.run(q, env=local_search_env)
    reward    = verifier(q, rollout.final_answer)
    update    = GRPO(rollout, reward)
```

No live web, no human labels, no API bills.

## Why it matters

- **State-of-the-art at small scale.** DR-Tulu2 is **4B parameters** and reaches SOTA on 9/10 open deep-research benchmarks — competing with much larger web-trained agents.
- **Sim-to-real transfer holds.** Agents trained only in the local sim perform on the live web about as well as agents trained against live search — the sim's task structure, not its surface fidelity, is what the model learns.
- **Turns research-agent training from infra problem into data problem.** A corpus + a teacher model + verifier code is all you need.
- **Parallel to [code-harness-agents](code-harness-agents.md).** Same move — abstract the environment into a cheap deterministic version with matching interface. Keep interfaces stable across train and test.

## Gotchas & tricks

- **Corpus coverage determines transfer.** The sim can only teach reasoning patterns that are expressible in queries over the chosen corpus. Research tasks far outside the corpus don't benefit.
- **Verifier correctness is the ceiling.** A buggy verifier teaches the agent to game it. Audit reward distributions across early training.
- **Seed-topic selection matters.** Poor seeds yield narrow question distributions, which generalize weakly. A mix of seed topics across domains gives broader transfer.
- **Index freshness.** The sim is a snapshot; real-world questions about recent events fall outside. Paper focuses on static-knowledge benchmarks.
- **Cost of generation vs. cost of training.** The teacher model + verifier writers are expensive per question but amortize across many RL steps; this is where the cost shifts.

## Sources

- Paper: *DR Tulu 2: Scaling Simulated Environments for Deep Research Agents* — anon et al., 2026 — [arXiv:2612.02821](https://arxiv.org/abs/2612.02821).
- Related: Tülu 3 (AI2) — origin of the "Tulu" naming and canonical RLVR recipe.
- Related: Search-R1, DeepResearcher — contemporary deep-research agent lines.
