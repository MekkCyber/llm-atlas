# Linear Attention

*Taxonomy — attention variants that reduce the $O(T^2)$ cost of softmax attention to $O(T)$ by replacing the softmax kernel with a factored form, usually at the price of state capacity.*

**TL;DR:** Softmax attention at long context is expensive and the KV cache is enormous. Linear-attention variants rewrite the kernel $\exp(q^\top k)$ as $\phi(q)^\top \phi(k)$, then exploit associativity to maintain a fixed-size recurrent state $S_t \in \mathbb{R}^{d \times d}$ rather than storing all past keys/values. Modern variants — **RetNet, Mamba-2, GLA, Gated DeltaNet** — add data-dependent gating to make the recurrence content-aware. The class finally has competitive quality at scale but suffers from a subtle stability problem: the recurrent update operator can be *non-normal*, causing training collapse on long contexts (see [gated-deltanet](gated-deltanet.md)).

**Related taxonomies:** [multi-head-attention](multi-head-attention.md) — the quadratic baseline.
**Depth files covered here:** [gated-deltanet](gated-deltanet.md) · [mla](mla.md) (adjacent: compression, not linearization)

---

## The problem

Softmax attention costs $O(T^2 d)$ compute and stores a KV cache of size $O(T \cdot H \cdot d_h)$ per layer. At 128K context and 128 heads, the cache dominates serving memory. Three families of fixes exist: **compression** (MLA), **sparsity** (sliding window, sparse attention), and **linearization** (this taxonomy). Linearization is the most structural: it replaces attention with a state-space-like recurrence, trading an $O(T^2)$ exact mechanism for an $O(T)$ bounded-state approximation.

## The shared pattern

Every variant maintains a **recurrent state** $S_t \in \mathbb{R}^{d \times d}$ (or a low-rank factorization) that is updated at each step:

$$
S_t = F_t \odot S_{t-1} + \phi(k_t) \otimes v_t
$$

where $F_t$ is a **forget / decay gate** (possibly data-dependent) and $\otimes$ is the outer product. The output at step $t$ is read as $\phi(q_t)^\top S_t$. Variants differ in:

- **Kernel** $\phi(\cdot)$ — ELU+1, exp, learned.
- **Gate structure** $F_t$ — scalar decay (RWKV-4), diagonal matrix (Mamba-2, RetNet), full matrix (GLA, DeltaNet).
- **Write rule** — additive ($\phi(k) \otimes v$), delta-rule (write-then-erase), attention-like.

## Variants

| Technique | Gate | Write rule | Notes |
| --- | --- | --- | --- |
| Linear Transformer | None | $\phi(k) \otimes v$ | Original (Katharopoulos '20); quality lags softmax. |
| RetNet | Scalar decay per head | $\phi(k) \otimes v$ | Fixed exponential decay; parallel-form training. |
| RWKV | Scalar decay per channel | Time-mixing + channel-mixing | Receptance gating; quality gap closes at scale. |
| Mamba-2 | Diagonal decay (selective SSM) | $Bk \otimes v$ | State-space + attention equivalence proof. |
| GLA (Gated Linear Attention) | Diagonal gate | $\phi(k) \otimes v$ | Yang et al.; strong at 1B–7B. |
| DeltaNet / GDN | Full gate | Write-then-erase (delta rule) | Highest capacity; stability issues. |
| [gated-deltanet](gated-deltanet.md) (Stable GDN-2) | Symmetric erasure + decay | Delta rule with symmetrized operator | Fixes non-normal state growth. |

## How to choose

- **Pure efficiency at any cost:** Linear Transformer or RWKV. Simple, cheap, quality gap.
- **Best quality, pure recurrent:** Gated DeltaNet / Stable GDN — closest to softmax at long context.
- **Best recurrent-attention hybrid:** Mamba-2 + attention layers (Jamba, Zamba). The practical SOTA for long-context base models in 2025–26.
- **Long context on a budget, quality first:** keep softmax but swap to **[MLA](mla.md)** — different family (compression, not linearization), but same bottleneck.

## Adjacent but distinct

- **[MLA](mla.md)** — shrinks the KV cache without changing attention's $O(T^2)$ compute; kept as softmax.
- **Sliding-window / sparse attention** — reduces compute by masking; still quadratic within the window.
- **Classical state-space (S4, S5)** — fixed (data-independent) recurrences; Mamba's selectivity is what crossed into the linear-attention tent.

## Sources

- Paper: *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention* — Katharopoulos et al., 2020.
- Paper: *Retentive Network (RetNet)* — Sun et al., 2023.
- Paper: *Mamba-2 / Transformers are SSMs are Transformers* — Dao, Gu, 2024.
- Paper: *Gated Linear Attention Transformers* — Yang et al., 2023.
- Paper: *Stable Gated DeltaNet-2* — Zhang et al., 2026 — [arXiv:2611.34051](https://arxiv.org/abs/2611.34051) — stability analysis.
