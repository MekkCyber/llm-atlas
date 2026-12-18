# User Attention Prediction
*Depth — the task of predicting which span of a model's reply the user actually cares about.*

**TL;DR:** A new evaluation task + 40,375-turn benchmark for multi-turn human-AI interaction. Given a conversation, predict the span of the model's next reply the user will focus on *right now*. Current frontier LLMs, retrieval-augmented agents, and SFT'd user models all score below 46% top-1 on mid-response turns; moving the correctly-predicted focus span to the front of the reply (prose unchanged) measurably improves end-to-end task success.

**Prereqs:** [../fundamentals/README.md](../fundamentals/README.md)
**Related:** [README.md](README.md), [../post-training/_post-training.md](../post-training/_post-training.md)

---

## What it is

A supervised prediction task framed on multi-turn conversations. For each user-model exchange, label the span inside the model's reply that the user acts on in their *next* turn. The resulting benchmark has 40,375 real-world turns across domains and conversation shapes.

The task is deliberately not "topic relevance" or "summarisation" — a reply can be entirely on-topic and still bury what the user wants to act on next.

## How it works

- **Label collection.** Focus spans are derived from user follow-ups: what the user quotes, clicks, or repeats indicates the span they were actually attending to.
- **Models evaluated.** Frontier LLMs zero-shot, long-term-memory frameworks, user-profiling agents, and SFT'd focus predictors.
- **Controlled multi-turn probes.** Replies are rewritten so the predicted focus moves to the front without changing prose. Downstream task success is then measured against unmodified baselines.
- **Metrics.** Top-1 hit-rate on the focus span is the headline, computed separately for "end-of-reply" turns (easy — the whole reply is the answer) and "mid-reply" turns (hard — the answer is partway through).

## Why it matters

Agentic systems increasingly rewrite, re-rank, or summarise model outputs. Without a model of *user attention*, those systems optimise for proxy signals (length, fluency) and leave usability on the table. This benchmark anchors the problem with a real dataset and shows the gain is non-trivial: front-loading the right span reduces the number of turns needed to complete a task.

## Gotchas & tricks

- SFT on this signal introduces **position-based shortcuts** (always pick the first clause) and *catastrophic forgetting* of general capabilities — fine-tune with care.
- Model scale is not the answer: larger models do not reliably beat smaller ones on mid-response turns.
- Focus signal from follow-ups is a proxy — users may silently use spans they never quote. Treat the benchmark as a lower bound.
- The measured win from reordering depends on the downstream task being multi-turn and goal-oriented.

## Sources

- Paper: *What Matters Right Now? Unpacking Attention Misalignment in Multi-Turn Human-AI Interaction* — Liu, Wang, Wang et al., 2026 — [arXiv:2612.11568](https://arxiv.org/abs/2612.11568)
