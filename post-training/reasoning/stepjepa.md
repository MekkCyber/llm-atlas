# StepJEPA
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A reasoning paradigm where each **logical step** is encoded as a latent block in representation space, and a causal transformer is trained with a **JEPA-style transition loss** to predict the *representation* of the next step rather than its token sequence. Reasoning happens as a sequence of latent-step predictions; token decoding is deferred until the final answer is needed. ~3.2× fewer forward passes than chain-of-thought at matched accuracy on deductive and arithmetic reasoning, with better out-of-distribution depth generalization.

**Prereqs:** [attention.md](../../fundamentals/attention.md), [long-cot-rl.md](./long-cot-rl.md)
**Related:** [long2short.md](./long2short.md), [mcts.md](./mcts.md)

---

## What it is

Chain-of-thought spends tokens on structure the model already knows how to continue — the "the next step is to compute X" scaffolding. StepJEPA observes that if each reasoning step corresponds to a compact latent block, the model can predict next-step *embeddings* directly, skipping the tokenization round trip. This is a Joint Embedding Predictive Architecture (JEPA) adapted to language-model reasoning.

## How it works

1. **Step blocks.** The input is a sequence of latent "step" blocks $s_1, s_2, \ldots, s_T$, each a fixed-size embedding vector (or small set of vectors) representing one logical step.
2. **JEPA transition loss.** The causal transformer predicts the *representation* of $s_{t+1}$ from $s_1, \ldots, s_t$:
   $$
   \mathcal{L}_{\text{JEPA}} = \sum_t \| \hat{s}_{t+1} - \text{sg}(s_{t+1}) \|^2
   $$
   where $\text{sg}$ is stop-gradient on the target encoder (standard JEPA trick to prevent representational collapse).
3. **Adaptive depth at inference.** The number of latent steps grows with problem difficulty — the model keeps predicting next-step embeddings until a learned halting condition triggers token-level decoding of the answer.

## Why it matters

- **3.2× fewer forward passes** than CoT at equal accuracy on deductive and arithmetic reasoning.
- **Better depth generalization.** Out-of-distribution on problem depth (more hops than training saw), StepJEPA degrades more gracefully than CoT.
- **Fits latent-reasoning family.** Joins Coconut, continuous CoT, and related "reason in representation space" lines as a cheaper, more extrapolative alternative to visible CoT.
- **Natural target for test-time scaling.** Each latent step is cheaper than a token span, so budget-aware inference can allow more steps per query.

## Gotchas & tricks

- **CoT still leads on dense NL word problems.** Where the problem content *is* the token detail (long passages, nuanced instructions), latent prediction loses signal CoT preserves.
- **Interpretability cost.** Latent reasoning is harder to monitor than token CoT — CoT monitoring (and CoT-based safety analyses) doesn't transfer directly.
- **JEPA collapse risk.** Without the stop-gradient and a reasonable target encoder, the transition loss can collapse to trivial constant-embedding solutions. Standard JEPA regularization (target-encoder EMA, variance / covariance penalties) matters here too.
- **Step boundaries need supervision.** The paper uses step-level training data where boundaries are explicit. On tasks without a clean step structure, discovering step boundaries is its own problem.

## Sources

- Paper: *StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Adaptive Latent Reasoning in Language Models* — Elshabrawy, Utiyama, Aji — MBZUAI — 2026 — [arXiv:2611.40377](https://arxiv.org/abs/2611.40377).
- Background: JEPA family (LeCun) and Coconut-style continuous chain-of-thought work.
