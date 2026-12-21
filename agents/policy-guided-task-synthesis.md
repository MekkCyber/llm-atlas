# Policy-Guided Task Synthesis (Cirrus-Search)
*Depth — an agent-RL recipe where the current policy's rollouts synthesize the next batch of training questions, inside a sealed local corpus.*

**TL;DR:** Fixed-curriculum RL for search agents either over-fits to the designer's prompts or leaks live-web contamination. Cirrus-Search (Xiong et al., Google Cloud AI, 2026) does neither: train SFT+async-RL on top of Qwen3.5-35B-A3B inside a sealed local corpus of ~645M documents, and let the current policy's search attempts *propose the next training prompts*. On BrowseComp-Plus (fixed-corpus) the agent scores 95.5%, and on BrowseComp (live) 85.6%, with further gains from a multi-agent variant.

**Prereqs:** [../post-training/grpo.md](../post-training/grpo.md), [../post-training/_rl.md](../post-training/_rl.md)
**Related:** [../post-training/rl-prompt-curation.md](../post-training/rl-prompt-curation.md) · [../case-studies/qwen2-5.md](../case-studies/qwen2-5.md) · [../systems/partial-rollouts.md](../systems/partial-rollouts.md)

---

## What it is

A training-time procedure for turning a general LLM into a *search agent* without relying on a pre-written curriculum or on the open web during training. Three design choices tie together:

- **Sealed corpus.** ~645M documents collected once. Training and evaluation on fixed-corpus benchmarks both resolve against this static snapshot, so there is no leakage from the live web into training.
- **Policy-driven prompt synthesis.** Rather than a fixed set of training questions, the policy's own search behavior is used to surface new candidate questions — essentially the current agent's near-misses and hard queries become the next step's prompts.
- **Asynchronous RL over SFT.** SFT warms the agent up to use the browser tools; async RL then runs long-horizon rollouts without blocking the trainer, with GRPO-shaped advantages.

## How it works

- **Trajectory generation.** The agent emits browser tool calls (search, open, follow) against the sealed corpus. Episodes are long-horizon: multiple searches per question, each with reads.
- **Reward.** Correctness against the question's gold answer plus process signals (format, tool-use validity).
- **Prompt synthesis inner loop.** Periodically the trainer harvests *mined queries* from recent rollouts — questions implied by the pages the agent dwelled on but could not answer — and adds them to the next training batch. The policy therefore chooses which part of the corpus to drill into next.
- **Async rollouts.** Rollouts run on a cluster independent from the learner, writing to a replay buffer. The learner consumes groups as they close ([partial-rollouts](../systems/partial-rollouts.md) is the matching infrastructure pattern).
- **Multi-agent variant.** Multiple instances of the agent are run with different tool budgets; their joint output is scored, which raises live-benchmark numbers further.

## Why it matters

- **Sealed-corpus training is reproducible.** Benchmark contamination is a chronic problem for search agents; fixing the corpus makes BrowseComp-Plus a clean target.
- **Self-curating curriculum.** Policy-driven prompt synthesis sidesteps the "write 10k hard questions by hand" bottleneck.
- **Strong numbers.** 95.5% on BrowseComp-Plus, 85.6% on live BrowseComp. For a 35B/A3B MoE this is competitive with much larger closed systems.
- **Fits async-RL stacks.** No new reward model and no new base — slots on top of existing GRPO/async pipelines.

## Gotchas & tricks

- **"Policy-generated prompts" ≠ "self-play."** The policy chooses *where to look*, not what the correct answer is. Gold answers must still come from the corpus or human annotators — or the loop drifts into reward hacking.
- **Sealed corpus bounds generalization.** The agent is only as diverse as the 645M-document snapshot; off-distribution live-web queries are handled worse than on-distribution ones. The live-benchmark gap (95.5 → 85.6) partly reflects this.
- **Async rollouts amplify staleness.** Long-horizon episodes make the rollout-vs-learner lag worse; either partial rollouts + stale-segment masking or a KL-to-rollout objective (e.g. [../post-training/reinforce-k.md](../post-training/reinforce-k.md)) are needed to stay stable.
- **Multi-agent gains cost tokens.** The variant that raises live-benchmark score runs several agents per query; serving cost scales accordingly.

## Sources

- Paper: *Training at the Capability Frontier: Self-Improving Search Agents via Policy-Guided Task Synthesis* — Xiong, Tang, Wu, Li, Yu, Google Cloud AI, 2026, [arXiv 2612.28290](https://arxiv.org/abs/2612.28290). Cirrus-Search-35B on Qwen3.5-35B-A3B, 645M documents, BrowseComp-Plus 95.5%, BrowseComp 85.6%.
