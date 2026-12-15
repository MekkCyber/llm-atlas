# Linear Attention

*Taxonomy — attention variants that replace softmax with a kernel that factorizes as $\phi(q) \cdot \phi(k)$, giving $O(N)$ time and memory in sequence length.*

**TL;DR:** Softmax attention is $O(N^2)$ because $\exp(q \cdot k)$ does not decompose into $\phi(q) \cdot \phi(k)$. Linear attention replaces softmax with a decomposable kernel, turning attention into a recurrence of fixed-size state — or equivalently, a linear RNN. The family splits by **how the kernel is chosen** (random features, learned maps, state-space hybrids) and **what regime it targets** (train from scratch vs post-hoc linearize). Modern SSM / Mamba hybrids are the practical end-point; training-free RF linearization of an already-trained softmax model is an open problem that the 2026 paper gives the first sharp bound on.

**Related taxonomies:** [_sparse-attention](_sparse-attention.md)
**Depth files covered here:** [random-feature-attention](random-feature-attention.md)

---

## The problem

Softmax attention dominates compute and memory at long context (LLM 100k+ tokens, video DiT 10k+ spatiotemporal patches). Sparse attention skips pairs; linear attention removes the quadratic cost entirely by making the kernel factorize:

$$
\text{softmax}(q \cdot k) \longrightarrow \phi(q) \cdot \phi(k)
$$

If $\phi$ is a fixed-dimensional feature map, attention becomes a recurrence: cache the state $S_t = \sum_{i \leq t} \phi(k_i) \otimes v_i$ and answer queries with $\phi(q_t) \cdot S_t$. Constant memory, linear time.

## The shared pattern

All variants pick $\phi$ to approximate softmax. Trade-offs:

- **Approximation fidelity.** How close is $\phi(q) \cdot \phi(k)$ to $\exp(q \cdot k)$? Determines quality.
- **Feature dimension $m$.** Higher $m$ = better approximation but more compute per step. Classical RF needs $m \gg d$ to match softmax.
- **Trainability.** Train from scratch vs post-hoc linearize of a softmax-trained model. Post-hoc is strictly harder because the model's weights were fit assuming softmax.
- **Pos-encoding compatibility.** Rotary / ALiBi interact with $\phi$; some maps commute with RoPE, some do not.

## Variants

| Technique | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| **Performer / FAVOR+** (no depth file yet) | random-feature map with positivity + orthogonality | $m$ must be large for fidelity | train-from-scratch long-context |
| **cosFormer** (no depth file yet) | $\phi$ based on $\cos$ with decay | breaks translation invariance | positional-prior tasks |
| [random-feature-attention](random-feature-attention.md) | post-hoc RF swap of trained softmax heads | only some heads are swappable | KV-budget-constrained deployment of pretrained models |
| **Mamba / state-space hybrids** (no depth file yet) | discretized linear state-space recurrences | different inductive bias than attention | mid-long context pretraining; SSM+attention hybrids |
| **GLA / RWKV family** (no depth file yet) | learned gates over linear attention state | more parameters, more care in init | medium-context LLMs with cheap inference |

## How to choose

- **Training a new long-context LLM** — SSM / Mamba hybrids (dense attention for a few layers, linear elsewhere). The practical default in 2025–2026.
- **Deploying an already-trained softmax LLM cheaply at long context** — per-head [random-feature-attention](random-feature-attention.md) on the swappable heads; keep softmax on the rest.
- **Ultra-short context** — just use dense attention + FlashAttention.

## Adjacent but distinct

- [_sparse-attention](_sparse-attention.md) — keeps softmax, skips pairs. Different family.
- [mla](mla.md) — reshapes KV cache for faster decode under dense softmax. Orthogonal.
- Classical RNNs — are linear-time recurrences but without the attention framing; linear attention is an RNN dressed up.

## Sources

- Paper: *Linear Transformers Are Secretly Fast Weight Programmers* — Schlag et al., 2021 — formalizes attention as a recurrence.
- Paper: *Rethinking Attention with Performers* — Choromanski et al., 2021 — FAVOR+ random-feature map.
- Paper: *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* — Gu, Dao, 2024 — state-space linearization at scale.
- Paper: *Can We Linearize Transformers without Training?* — Chijiwa et al., 2026 — RF swap of trained softmax heads. See [random-feature-attention](random-feature-attention.md).
