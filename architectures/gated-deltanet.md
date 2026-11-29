# Gated DeltaNet
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A linear-attention / fast-weight architecture that writes a Δ-rule update into a matrix-valued recurrent state, with a multiplicative gate that lets the model partially reset the state between tokens. Faster than softmax attention at long context, but the baseline version suffers from recurrent-state instability — the state's spectral norm drifts upward and the model blows up past the context length it was trained on. *Stable Gated DeltaNet-2* diagnoses the cause and fixes it with a tighter gate parameterization plus a per-update normalization, keeping the state provably bounded.

**Prereqs:** [attention](../fundamentals/attention.md), [multi-head-attention](multi-head-attention.md)
**Related:** [mla](mla.md), [qk-norm](qk-norm.md)

---

## What it is

A linear-attention variant where the per-token "attention" is a matrix-valued recurrent state $S_t \in \mathbb{R}^{d_k \times d_v}$ updated by the Δ-rule — a one-step error-correcting write that reads what's currently stored at the query key, computes the error against the new value, and writes the error back scaled by a learning rate. A multiplicative gate $g_t \in (0,1)$ lets the model partially forget the state before each write. Attention cost is $O(S \cdot d^2)$, not $O(S^2 \cdot d)$: the model is a linear recurrence over sequence.

## How it works

Per token, with query $q_t$, key $k_t$, value $v_t$, gate $g_t$, learning rate $\beta_t$:

1. **Gate (forget):** $S_t' = g_t \cdot S_{t-1}$ — shrink the state by the gate.
2. **Read:** $v_t^{\text{old}} = (S_t')^\top k_t$ — what's currently stored at key $k_t$.
3. **Write:** $S_t = S_t' + \beta_t \cdot k_t \cdot (v_t - v_t^{\text{old}})^\top$ — Δ-rule update.
4. **Output:** $o_t = S_t^\top q_t$.

Plain Gated DeltaNet trains fine but the induction above can let $\|S_t\|$ grow unboundedly when $g_t$ is close to 1 and $\beta_t \cdot \|k_t\| \cdot \|v_t - v_t^{\text{old}}\|$ is large. In bf16 the state overflows at sequences the model wasn't trained on. *Stable Gated DeltaNet-2* couples the gate and the learning rate so that the operator $g_t \cdot I + \beta_t k_t k_t^\top$ has spectral radius ≤ 1 by construction, and normalizes the Δ update in-flight. The fast-weight read/write interface is unchanged.

## Why it matters

Linear attention variants (Mamba, RWKV, DeltaNet, GLA) compete with softmax attention on long context — they amortize cheaply because the recurrent state is fixed-size — but have repeatedly tripped on "trains fine, blows up at inference length X." A principled stability fix that doesn't change the modeling interface makes the family a more drop-in alternative to softmax attention in production, especially for 64k+ context where softmax KV cache memory starts hurting.

## Gotchas & tricks

- **Stability failure is length-dependent, not loss-dependent.** The loss curve looks healthy; the state matrix quietly accumulates norm. Checking $\|S_t\|$ during long rollouts catches the bug.
- **bf16 vs fp32.** The instability is far worse in bf16. A model that looks stable in fp32 validation can blow up in bf16 serving.
- **Don't drop the gate.** Removing $g_t$ (DeltaNet without gating) is more unstable, not less — the gate is a necessary release valve, the fix is to constrain its range, not remove it.
- **Interacts with chunked kernels.** Fast DeltaNet kernels operate in chunks; the per-token stability bound has to be respected chunk-wise, not just globally.

## Sources

- Paper: *Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability* — Zhang et al., 2026 — [arXiv:2611.34051](https://arxiv.org/abs/2611.34051).
- Paper: *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* — Yang et al., 2024 — original DeltaNet.
- Paper: *Gated Linear Attention Transformers with Hardware-Efficient Training* — Yang et al., 2024 — GLA / gating in the family.
