# Recursive Self-Improvement (RSI)
*Taxonomy — agents that iteratively generate the data, rules, or policies that train their successors, with inheritance across rounds.*

**TL;DR:** RSI isn't just "LLM writes code, LLM runs code, LLM iterates." It's the *inheritance* that makes it recursive: each outer round distills reusable artifacts (rules, reward models, policies, specialist tools) and seeds the next round with them. The field is converging on a two-loop pattern — inner refinement loop, outer artifact-distillation loop — with important design choices on what the outer loop actually carries forward.

**Related taxonomies:** [_rl](../post-training/_rl.md), [_post-training](../post-training/_post-training.md)
**Depth files covered here:** [reflective-fine-tuning](reflective-fine-tuning.md) · ...

---

## The problem

Naive "self-improvement" loops plateau. An agent that writes code, runs it, and iterates will quickly hit local optima: it keeps proposing minor variations on its best-so-far solution, exhausts the search space its prior knowledge supports, and stalls. The missing ingredient is *inheritance* — compressing lessons from this round of search into an artifact that changes what search *looks like* in the next round.

Every RSI system is really answering the same design question: **what does the outer loop keep?**

---

## The shared pattern

Every RSI system has two nested loops:

- **Inner loop.** Local refinement — propose candidates, evaluate against a verifier, keep what wins. This is the "agent" part.
- **Outer loop.** Distillation — compress what was learned this round into an inherited artifact (rules, data, policy weights, archive). The outer loop seeds round $r+1$ with `inherit($r)`. This is what makes it *recursive*.

Design axes: *what evaluation signal the inner loop uses*, *what the outer loop distills into*, *how aggressively the next round is seeded*, and *what prevents distilled artifacts from narrowing capability*.

---

## Variants

| Technique | Outer-loop artifact | Inner-loop signal | When it wins |
| --- | --- | --- | --- |
| [**Reflective fine-tuning**](reflective-fine-tuning.md) (AuroRUA 2026) | SFT dataset of corrected trajectories | Failure + audit reflection | Multi-turn agent training with simulators |
| **RSI-Kernel** (Meituan 2026) — *no depth file yet* | Mechanism rules + conditional search policy | Kernel benchmark score | Agentic code optimization (CUDA kernels, systems) |
| **STaR / ReST / ReSTEM** (2023–24) — *no depth file yet* | Trajectories (correct-only) | Final answer | Math / reasoning SFT loops |
| **AlphaEvolve** (DeepMind 2024) — *no depth file yet* | Code patches + evolutionary archive | Solver score on hard problems | Open-ended scientific discovery |
| **Agent Co-Evolution** (various) — *no depth file yet* | Updated reward model + updated policy | Self-play / coevolution | Game-like / adversarial domains |
| **Textbook synthesis** (phi-family) — *no depth file yet* | Synthetic pretraining data | Model's own perplexity / filter | Small-model data bootstrapping |

Each variant differs in what it carries from round $r-1$ to round $r$, and in what verifier gates its inner loop.

---

## How to choose

**If you have a deterministic verifier** (a compiler, a test suite, a benchmark that can't be gamed) — build around it. Inner-loop signal is cheap and sharp. RSI-Kernel-style mechanism-rule distillation is the modern default.

**If verification is soft** (another LLM's judgment) — be extremely careful. Soft verifiers drift as the policy drifts; outer loops based on them loop into their own biases. Pair a soft verifier with a hard external anchor (held-out test set, human preference, downstream deployment metric).

**If you only have simulator rollouts with sparse rewards** — use [reflective-fine-tuning](reflective-fine-tuning.md) or ReSTEM-style trajectory filtering. The inner loop is rejection sampling; the outer loop is SFT on survivors.

**If the task space is open-ended** (no benchmark covers everything to improve) — evolutionary-archive outer loops (AlphaEvolve-style) outperform fixed-verifier ones because they can preserve diversity rather than collapse to the single best.

### What the outer loop should *not* be

- **Just the latest weights.** That's SFT on successful rollouts, not RSI — no inherited artifact beyond parameters, no abstraction.
- **An LLM's self-summary of "what I learned."** Treat explicit-language artifacts as heuristic hints, not as the operational inheritance. The latter must be executable (dataset, rule-set, policy weights).

---

## Adjacent but distinct

- **Self-distillation** ([post-training/self-distillation-from-feedback](../post-training/self-distillation-from-feedback.md)) — one-shot: the model trains on its own outputs with no recursive artifact. A single round.
- **Reflexion / inference-time self-criticism** — no training; the "improvement" lives in the current prompt context only.
- **Curriculum learning** — the outer loop changes the *task distribution*, not an agent artifact. Cousin technique.
- **Standard RL** — can produce RSI-like effects but with a fixed reward function and no distillation beyond policy weights.

---

## Sources

- Paper: *Understanding the "Recursive" in Recursive Self-Improvement: Lessons from Automated Kernel Optimization* — Meituan LongCat Team, 2026 — [arXiv:2612.33075](https://arxiv.org/abs/2612.33075)
- Paper: *AuroRUA: Training VLMs into Open-Source Robot-Use Agents with Reflective Fine-Tuning* — Li et al., 2026 — [arXiv:2612.31345](https://arxiv.org/abs/2612.31345)
- Paper: *STaR: Self-Taught Reasoner* — Zelikman et al., 2022 — early reasoning-trace self-improvement.
- Paper: *AlphaEvolve: a coding agent for scientific and algorithmic discovery* — DeepMind, 2024.

---

