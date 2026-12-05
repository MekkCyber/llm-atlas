# Speculative decoding (autoregressive LLM)

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A small **drafter** model proposes $k$ tokens ahead; the big **target** model verifies all $k$ with one batched forward pass by comparing their logits. Accepted tokens are output for free; the first rejected token is resampled from a corrected distribution. The output distribution is **exactly** the target's — same quality, usually 2–3× lower wall-clock latency.

**Prereqs:** [attention](../fundamentals/attention.md), [transformer-block](../architectures/transformer-block.md)
**Related:** [_speculative-decoding (taxonomy)](_speculative-decoding.md), [mtp](../pre-training/mtp.md)

---

## What it is

Autoregressive decoding is bandwidth-bound: each token forces one full target-model forward pass that reads all weights to emit one scalar per layer. Speculative decoding breaks this serial dependency by **amortizing** the target's forward over $k$ speculated tokens.

The scheme preserves the target distribution exactly — unlike distillation, you don't need to re-tune downstream pipelines or redo evals.

## How it works

Let $M_q$ (drafter, small) and $M_p$ (target, large) share a tokenizer and output probabilities $q(\cdot \mid \text{ctx})$ and $p(\cdot \mid \text{ctx})$.

```
tokens = []
while not done:
    # 1. Draft k tokens auto-regressively from M_q
    for i in 1..k:
        t_i ~ q(· | ctx + t_1..t_{i-1})
    # 2. One batched M_p forward over all k positions
    p_1, ..., p_k = M_p.logits(ctx + t_1..t_k)
    # 3. Accept-reject per position
    for i in 1..k:
        if uniform() < min(1, p_i(t_i) / q_i(t_i)):
            tokens.append(t_i); continue
        else:
            # Resample from corrected distribution
            r = max(0, p_i - q_i); r /= r.sum()
            tokens.append(sample(r)); break
    else:
        # All accepted — bonus token from M_p's next-position prediction
        tokens.append(sample(p_{k+1}))
```

The accept rule $\min(1, p/q)$ is an importance-sampling correction: a token likely under the target relative to the drafter is kept; one that the drafter *over*-weighted is thrown out. The resampling distribution $\max(0, p-q)$ exactly removes the drafter's contribution, so the output distribution equals $p$.

## Why it matters

- **Latency is king for chat.** 2–3× lower per-token latency, no quality loss, no retraining of the target. This is the cheapest win in LLM serving.
- **Scales with target/drafter gap.** Bigger target + capable drafter = more amortization. A 70B target with a 7B same-family drafter typically accepts 3–5 tokens per round.
- **Composes with batching.** Works inside continuous batching; the drafter's cost is marginal.

## Gotchas & tricks

- **Tokenizer and vocab must match.** The probability ratio only makes sense if $p$ and $q$ live on the same vocabulary.
- **Drafter quality dominates.** A drafter that disagrees with the target on routine tokens wastes its $k$-token budget; accept rate drops below 2 and the scheme loses to plain decoding (due to drafter overhead).
- **Temperature and nucleus sampling interact.** The acceptance rule must be applied to the *same* sampling distribution the user asked for, not a greedy variant.
- **Tree drafting > chain drafting.** Proposing a tree of $k$ continuations (e.g. top-2 at each step) and verifying the tree in one forward typically doubles accepted tokens per round. See EAGLE, Medusa.
- **Self-drafting avoids the pairing problem.** EAGLE/Medusa add a few extra "draft heads" to the target itself — no separate model, no vocab mismatch, but requires fine-tuning the target.
- **Streaming vs. batching.** Verification uses one target forward per draft round; in a busy server, this must be scheduled against other users' prefills/decodes.

## Sources

- Paper: *Fast Inference from Transformers via Speculative Decoding* — Leviathan, Kalman & Matias, 2023 — the chain-based scheme and the $\min(1, p/q)$ rule.
- Paper: *Accelerating Large Language Model Decoding with Speculative Sampling* — Chen et al. (DeepMind), 2023 — the parallel formulation.
- Paper: *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty* — Li et al., 2024 — self-draft with feature-level autoregression.
- Paper: *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads* — Cai et al., 2024.
