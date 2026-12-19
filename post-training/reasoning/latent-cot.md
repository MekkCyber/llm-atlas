# Latent Chain-of-Thought
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A model reasons through **continuous hidden states** instead of decoded text tokens, then emits only the final answer. Avoids per-token vocabulary bottleneck and lets the model use representations that don't round-trip through language. The failure mode is **state collapse**: outcome-only training compresses the latent trajectory toward a single exit point. Fix: an auxiliary distillation loss that aligns the student's principal direction (core logical form, via SVD) with the teacher's and spreads the orthogonal subspace (semantic transitions). From *Geometric Decomposition of Reasoning Logic in Latent Spaces* (2026).

**Prereqs:** [long-cot-rl.md](./long-cot-rl.md), [prm.md](./prm.md), [../rlvr.md](../rlvr.md)
**Related:** [../../interpretability/README.md](../../interpretability/README.md), [orm.md](./orm.md)

---

## What it is

Standard chain-of-thought generates reasoning as text tokens — each step is sampled from the vocabulary, re-embedded, and attended over on the next step. Latent CoT keeps the reasoning in continuous hidden states: the model's own residual stream is extended across "thinking steps," and only the final step produces output tokens.

Advantages:
- No tokenization bottleneck on the reasoning channel.
- Representations can encode superpositions the vocabulary can't.
- Parallelism-friendly on specialized decoders.

Disadvantage: outcome-only training provides no supervision on the trajectory itself, so the model learns *to arrive at the right answer*, not *to traverse a legible reasoning path*. States collapse.

## How it works

### The latent reasoning loop

Pick $T$ thinking steps. At each step $t$, append a "thinking token" whose embedding is the model's own hidden state $h_t$, not a vocabulary embedding. Run the transformer; take the resulting $h_{t+1}$ as the next thinking token. After $T$ steps, decode the answer from $h_T$ into tokens as usual.

### State collapse under outcome-only RL

With a terminal reward (correct/incorrect), gradients only flow via the final answer. Across training, the intermediate $\{h_1, \ldots, h_T\}$ collapse toward a single direction — the "exit point" — because every reward-shaping gradient pushes them toward whatever is nearest to the answer manifold. Hard problems that need branching / redirections underperform sharply.

### SVD-based remedy

Compute the compact SVD of a teacher's latent trajectory $[h_1, \ldots, h_T]$. The **principal direction** $u_1$ tracks the core logical form; the **orthogonal subspace** $U_\perp$ tracks semantic transitions (redirections, sub-case switches).

Add an auxiliary distillation loss with two parts:

$$
L_{\mathrm{aux}} = \alpha \cdot \big\| u_1^{S} - u_1^{T} \big\|^2 \;+\; \gamma \cdot -\mathrm{spread}\big(U_\perp^{S}\big)
$$

Term 1 aligns the student's principal direction with the teacher's. Term 2 maximizes the spread of the student's states across the orthogonal subspace (rewards *not* collapsing). Combined with outcome reward, this keeps the latent trajectory legible while still optimizing for the answer.

### Results

On Llama 3 and Qwen 3 models: **12.7%–35.5% relative Pass@1 improvements** over outcome-only latent-CoT on hard math reasoning. Confirms the diagnosis (outcome-only collapses states) and the cure (geometric distillation).

## Why it matters

Decoded CoT has been the dominant reasoning format because it's trainable with standard RL, auditable with a judge, and legible to humans. Latent CoT has been seen as a promising direction with performance issues. The geometric-decomposition result is the first precise diagnosis and remedy, and it suggests latent-CoT training recipes that *don't* give up legibility — the principal direction aligned with a teacher's gives a grounded, inspectable "logical shape" even without decoded text.

Expect more interpretability-grounded latent-CoT work next year.

## Gotchas & tricks

- **Teacher trajectory shape** dominates results — a teacher whose own trajectories collapse propagates the problem.
- **Spread term can over-diffuse.** Too high $\gamma$ ⇒ states spread across unrelated directions and quality drops.
- **$T$ (number of thinking steps) matters.** Too few ⇒ no space to reason; too many ⇒ waste of compute.
- **Cannot be audited the same way as decoded CoT.** CoT monitors have to read latent trajectories through a probe, not directly — a real hurdle for safety.
- **Composes with standard outcome reward** — the auxiliary loss is additive, not a replacement.

## Sources

- Paper: *Geometric Decomposition of Reasoning Logic in Latent Spaces* — anonymous, 2026 — [arXiv:2612.28819](https://arxiv.org/abs/2612.28819).
