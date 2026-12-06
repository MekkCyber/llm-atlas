# Recurloop Transformer
*Depth — a transformer that loops shared layers in depth *and* passes each token's final residual state forward to the next token.*

**TL;DR:** Two recurrence axes layered on top of each other. **Depth loop:** reuse the same transformer block N times (parameter sharing across depth). **Token loop:** pass the final residual of token *t* as a seed for token *t+1*'s forward pass (Mamba-flavoured temporal recurrence). Trained at 113M–1.3B scale, Recurloop beats matched-params and matched-FLOPs transformer and looped-transformer baselines, with up to **2.39× FLOP efficiency** and faster H100 wall-clock. Inference uses **full-prefix decoding with parallel KV caching** to amortise the depth loop.

**Prereqs:** [transformer-block](transformer-block.md), [attention](../fundamentals/attention.md)
**Related:** [mla](mla.md), [multi-head-attention](multi-head-attention.md)

---

## What it is

A transformer variant with two kinds of recurrence:

- **Depth recurrence** (parameter sharing). N "effective" layers are actually one physical block applied N times, in the style of the Universal Transformer family.
- **Cross-token recurrence** (temporal). After token *t*'s forward pass, its final residual state is fed into token *t+1*'s block inputs, so information flows along the sequence axis independent of attention.

## How it works

Per token *t*:

```
h0_t = embed(x_t) + prev_residual                 # prev_residual = final state of token t-1
for i in range(N):
    h_(i+1)_t = Block(h_i_t, KV_cache_of_prefix)  # same Block N times
final_residual_t = h_N_t
logits_t = Unembed(h_N_t)
# emit next token; carry final_residual_t to token t+1
```

- `Block` is a shared transformer block; `N` is the effective depth. A single set of weights, applied N times.
- The depth loop shares the KV cache across iterations.
- The cross-token residual seeds the next token's h0, giving a continuous channel outside attention.
- Inference uses **full-prefix decoding** with **parallel KV caching** — the N depth-loop iterations within one token are amortised so the depth loop does not multiply wall-clock cost.

## Why it matters

- Previous looped transformers (Universal Transformer, Depthwise-Recurrent) showed FLOP-matched gains at the cost of wall-clock. Recurloop reportedly improves *both* FLOP efficiency and H100 wall-clock, which makes depth-loop designs a serious weight-efficient scaling candidate again.
- Cross-token recurrence gives a strict superset of standard transformer information flow for a negligible parameter addition, with the information channel independent of attention windowing.
- Weight-efficient scaling (more "depth" without more parameters) matters most at inference where memory, not compute, dominates.

## Gotchas & tricks

- Depth loops amplify any residual-stream pathology; stability requires careful normalisation choices. See [reordered-norm](reordered-norm.md).
- Cross-token residuals create a sequential dependency that complicates sequence parallelism — the paper's parallel KV caching addresses the depth loop, not the token loop.
- Acceptance into existing serving stacks depends on KV-cache layout support; current vLLM-style systems assume per-layer KVs, not per-depth-iteration.
- The scaling story is validated at 113M–1.3B. Behaviour at 10B+ is open.

## Sources

- Paper: *Recurloop Transformer: Superposition Across Depth and Tokens* — Zhouchen Lin, Jiyan He et al., Peking University — arXiv 2612.03907.
- Prior art: Universal Transformer — Dehghani et al., 2018. Looped transformers — Giannou et al., 2023.
