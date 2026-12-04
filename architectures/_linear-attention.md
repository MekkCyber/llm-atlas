# Linear Attention

*Taxonomy — subquadratic attention variants with a $d \times d$ (or $d^2 \times d$) running state instead of a growing KV cache.*

**TL;DR:** Softmax attention is $O(T^2)$ compute and $O(T)$ memory per layer, which breaks at 1M+ tokens. Linear attention replaces the softmax with a kernel $k(q,k) = \phi(q)^\top \phi(k)$ so that attention can be rewritten as $\phi(Q)\,(\phi(K)^\top V)$, with a finite-size recurrent state. The design space sits on three axes: **which feature map $\phi$** (positive, random-feature, exact kernel), **how the state updates** (sum, exponential decay, delta rule, gated delta), and **what builds the K/V pairs** feeding the update (convolution, SWA, projection).

**Related taxonomies:** [_moe.md](_moe.md), [_normalization.md](_normalization.md)
**Depth files covered here:** [born-attention](born-attention.md) · [sliding-window-attention](sliding-window-attention.md) · [multi-head-attention](multi-head-attention.md) · [mla](mla.md)

---

## The problem

Softmax attention has three costs that compound at long context:

1. Per-token compute is $O(T)$ (attend over the full context), so prefill is $O(T^2)$.
2. The KV cache is $O(T)$ per layer — multi-GB at 1M tokens.
3. The softmax normalization *couples every key* to every other key, so you cannot summarize history into a fixed-size state.

Linear-attention variants all drop the softmax so that the operator becomes **associative in $K$** and admits a finite running state.

## The shared pattern

```
state  S_t  :=  update(S_{t-1}, phi(k_t), v_t)         # finite size
output y_t  =   phi(q_t) ⋅ readout(S_t)
```

Each variant picks:
- **A feature map $\phi$** (identity + ReLU, positive random features, cosine, exact Born density matrix).
- **An update rule** (plain sum, exponential decay, delta rule, gated delta).
- **How to construct the K/V pairs** entering the update (identity, 1-D short convolution, sliding-window attention, MLP projection).

The state is interpretable as an **online-learned regression model** whose "training examples" are the $(k, v)$ pairs — a framing that makes it clear why K/V construction matters as much as the update rule.

## Variants

| Technique | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| [born-attention](born-attention.md) | Born rule $|\langle q,k\rangle|^2$, density-matrix exact kernel | State is $d^2$ not $d$; needs complex q/k | 1M+ context, head dim small to moderate |
| [sliding-window-attention](sliding-window-attention.md) | Content-dependent *local* softmax over a window | Local only — needs a global mechanism alongside | As the K/V-construction stage of a Delta-Rule net |
| Linear Attention (Katharopoulos 2020) | $\phi$ = ELU+1 | Approximation quality poor at long context | Short to medium context, legacy baselines |
| Performer | $\phi$ = positive random features | Random features add variance | When you want a drop-in softmax approximation |
| DeltaNet / Gated DeltaNet | State updated by delta rule (write-fast-forget-slow) | Needs K/V construction stage; harder to parallelize | Reasoning, retrieval, long context |
| RWKV / RetNet | Exponential-decay state | Forgets uniformly | Streaming, simple long-context |
| Mamba / SSM | Selective state-space with input-dependent gates | Not strictly attention; different training recipe | Long sequences, mixed with attention |

## How to choose

- **Default modern pick for new models**: a **hybrid** of sliding-window softmax (local) + a linear-attention branch (global), as in Jamba / Gemma 2 / Griffin.
- **For pure long-context inference** (1M+): Born attention with fixed decay, or Gated DeltaNet — both give constant-size state.
- **For efficient retrieval-heavy tasks**: DeltaNet variants with Delta-Rule update beat exponential-decay variants.
- **For short-context speed on legacy hardware**: Performer/FAVOR+ remains a cheap drop-in.
- **K/V construction matters**: swapping the 1-D convolution for a short SWA (SWGDN) gives free gains on top of any Delta-Rule net.

## Adjacent but distinct

- **[mla](mla.md)** — compresses the KV cache but keeps full softmax attention; a KV-geometry story, not a kernel story.
- **MoE taxonomies ([_moe](_moe.md))** — scale **width** via sparsity; linear attention scales **context** via state reuse. They compose.
- **Speculative decoding** — orthogonal inference optimization; does not change the attention operator.

## Sources

- Katharopoulos et al. — *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention* (2020).
- Choromanski et al. — *Rethinking Attention with Performers* (2020).
- Yang et al. — *Gated Delta Networks: Improving Mamba2 with Delta Rule* (2024).
- Gu & Dao — *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (2023).
- *Born Attention is Linear* — 2026 — [arXiv:2612.02459](https://arxiv.org/abs/2612.02459).
- *SWGDN: Improving Gated Delta Networks with Sliding-Window Attention* — 2026 — [arXiv:2611.33257](https://arxiv.org/abs/2611.33257).
