# Born Attention
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Attention where the per-key weight is $|\langle q, k \rangle|^2 / \sum_{k'} |\langle q, k' \rangle|^2$ (complex-valued query/key, squared magnitude, row-normalized — the Born rule from quantum measurement). The core result is that this is **exactly** a linear attention with a $d^2$-dim feature map (density-matrix trace form), giving $O(Td^2)$ causal compute and a **constant-size** decoding state that does not grow with context. An optional fixed decay inside the state restores "forgetting" for long context.

**Prereqs:** [multi-head-attention.md](./multi-head-attention.md), [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [_linear-attention.md](./_linear-attention.md) · [sliding-window-attention.md](./sliding-window-attention.md) · [mla.md](./mla.md) · [../fundamentals/rope.md](../fundamentals/rope.md)

---

## What it is

Standard softmax attention has the problem that the KV cache grows linearly with context length, so inference memory and per-token latency blow up at 1M+ tokens. **Linear attention** rewrites $\text{attn}(Q,K,V) = \phi(Q) \big(\phi(K)^\top V\big)$ with a feature map $\phi$ to get a $d \times d$ running state, but the usual $\phi$ (positive feature, random features, etc.) *approximates* softmax, and quality suffers at scale.

Born-rule attention replaces softmax with the Born rule: treat $q$ and $k$ as complex vectors (or augment the representation with an imaginary channel) and use $|\langle q, k\rangle|^2$ as the un-normalized weight. The key algebraic fact: $|\langle q, k\rangle|^2 = \text{tr}(|q\rangle\langle q| \cdot |k\rangle\langle k|)$ — a trace inner product of rank-1 density matrices. That is exactly a kernel with feature map $\phi(x) = \text{vec}(xx^\dagger) \in \mathbb{C}^{d^2}$.

## How it works

For a sequence of length $T$ with head dim $d$:

- Causal state (running sum of outer products):
  $$S_t = \sum_{s \le t} \phi(k_s) \otimes v_s \in \mathbb{C}^{d^2 \times d_v}, \quad Z_t = \sum_{s \le t} \phi(k_s)$$
- Decoding: $y_t = \phi(q_t)^\top S_t / \phi(q_t)^\top Z_t$ — **no cache**, state size $d^2 \cdot (d_v + 1)$.
- Optional **fixed decay** $\lambda < 1$: $S_t = \lambda S_{t-1} + \phi(k_t)\otimes v_t$ — adds forgetting without changing state size.
- Higher **Born power** $p$: use $|\langle q, k\rangle|^{2p}$; feature-map dim grows as $d^{2p}$, approximation to softmax tightens.
- **RoPE** compatibility is exact: rotations on complex $q, k$ commute with the squared-magnitude score.

## Why it matters

Three concrete wins at long context:
1. **Decoding state is constant** (~6.4 MB/layer in a GPT-2 head), versus multi-GB FlashAttention-2 caches at 1M tokens.
2. **Exact** (not approximate) — no surprise accuracy cliff at scale the way random-feature linear attentions have.
3. Reported ~11× prefill speedup over FA-2 at 1M tokens in the source paper, with a fused Triton version reaching training parity around 64k context.

Trade-off: state size is $d^2$, so head dim matters more than in softmax attention; low-$d$ heads win, high-$d$ heads lose the asymptotic advantage.

## Gotchas & tricks

- **Attention dilution without decay**: plain $p=1$ Born trails softmax by up to 0.77 nats at 16k context because the state cannot forget. The fixed-decay variant closes most of this gap.
- **Complex vs real residual stream**: the operator works on a real stream but is tighter when the model carries a complex residual.
- **Byte-level models benefit disproportionately** — small constant-state Born+decay models beat much larger hierarchical Mamba-Transformer baselines at the same sequence window.
- The source paper is small-scale (short training runs, few seeds). Not yet validated at frontier-model scale.

## Sources

- Paper: *Born Attention is Linear: Exact Sub-Quadratic Attention and Constant-State Inference from Quantum Measurement* — 2026 — [arXiv:2612.02459](https://arxiv.org/abs/2612.02459)
- Marcel Crasmaru — CNet / complex-valued transformer framework (prior art the paper builds on).
