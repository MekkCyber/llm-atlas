# Linear attention

*Taxonomy — attention variants whose cost is linear, not quadratic, in sequence length.*

**TL;DR:** Softmax attention is $O(S^2)$ in sequence length; linear attention replaces the softmax with a kernel that factorizes, turning attention into a linear recurrence over a fixed-size state. That buys $O(S)$ compute and $O(1)$-per-token memory at the cost of expressivity — the fixed state is a bottleneck. The modern defaults use data-dependent gates and Δ-rule updates (Mamba, Gated DeltaNet) to recover some of the lost expressivity without giving up the recurrence.

**Related taxonomies:** [_moe](_moe.md)
**Depth files covered here:** [gated-deltanet](gated-deltanet.md)

---

## The problem

Softmax attention reads every past token at every step — exact and expressive, but $O(S^2)$ compute and $O(S)$ KV cache. At 100k+ context this is the serving bottleneck. Linear variants trade some expressivity for constant per-step state: a matrix-valued hidden $S_t \in \mathbb{R}^{d_k \times d_v}$ that summarizes the past.

## The shared pattern

All variants replace softmax attention with a recurrence:

$$S_t = f(S_{t-1}, k_t, v_t, \text{gate}_t); \quad o_t = g(S_t, q_t)$$

Differences reduce to (a) what the write rule is (plain outer-product, Δ-rule, HiPPO), (b) whether a data-dependent gate controls forgetting, and (c) what the read rule is (linear map, SSM convolution). They share the property that inference is $O(1)$ memory per layer per sequence — no KV cache.

## Variants

| Technique | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| Linear attention (original) | Replace softmax with $\phi(q) \phi(k)^\top$ kernel | Weakest expressivity; poor on retrieval | Baseline / theoretical reference |
| Mamba / S6 (no depth file yet) | Selective SSM with data-dependent $\Delta$ | Strong on long-range, weaker on retrieval than softmax | Long-context LMs, state-track tasks |
| RWKV (no depth file yet) | Receptance-weighted key-value with time-decay | Decode-friendly, RNN-style training issues at scale | Edge / streaming deployments |
| GLA (no depth file yet) | Linear attn with data-dependent gate on the state | Hardware-efficient, competitive at scale | When you want softmax-style attn + fast decode |
| [gated-deltanet](gated-deltanet.md) | Δ-rule write + gate; stable variant bounds spectral norm | Needs careful gate parameterization | Best mid-size linear-attn baseline as of 2026 |

## How to choose

- **Default** for long-context LMs where retrieval matters: hybrid — most layers linear, a few softmax. Pure linear is usually worse on needle-in-haystack than a 1:7 hybrid.
- **Edge / streaming only:** Mamba or RWKV — the constant-memory decode is the whole point.
- **Retrieval-heavy, long context:** stay softmax with an MLA-style KV cache compression; linear attention still trails on hard retrieval at 2026.
- **Research baseline for Δ-rule work:** Gated DeltaNet (stable variant); it's the cleanest ablation target.

## Adjacent but distinct

- **KV-cache compression** ([mla](mla.md)): keeps softmax attention and compresses what it caches. Different family — linear attn drops the cache, MLA shrinks it.
- **Sparse / sliding-window attention:** $O(S \cdot w)$ instead of $O(S)$; still softmax, just over a windowed receptive field.
- **State-space models for signals** (classical S4): SSM is the mechanism; linear attention frames the *interface*. Modern Mamba is both at once.

## Sources

- Survey: *A Survey of Linear Attention Transformers* — Yang et al., 2024.
- Paper: *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention* — Katharopoulos et al., 2020 — origin of the $\phi(q)\phi(k)^\top$ trick.
- Paper: *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* — Gu & Dao, 2024.
- Paper: *Stable Gated DeltaNet-2* — Zhang et al., 2026 — [arXiv:2611.34051](https://arxiv.org/abs/2611.34051).
