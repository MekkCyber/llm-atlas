# Delta-Softmax Attention
*Depth — a softmax-attention variant with learned key-selective erasure for long-context recall.*

**TL;DR:** Standard attention cannot "unremember." Once a draft, scratch state, or revised fact lands in the KV cache, it competes with persistent facts for softmax mass forever. Delta-Softmax adds a learned **erasure gate** that marks specific cached keys as overwritten and subtracts their contribution from the softmax normalization, keeping surviving keys unchanged and enabling constant-memory scaling under long contexts. Pretrains from scratch at 125M–345M, and lands as a **~0.38%-parameter adapter** on top of a frozen Qwen3.5-9B.

**Prereqs:** [attention](../fundamentals/attention.md), [multi-head-attention](multi-head-attention.md)
**Related:** [mla](mla.md), [transformer-block](transformer-block.md)

---

## What it is

Softmax attention over an edit log, not a write-once buffer. The KV cache stores keys and values as before, plus a per-key *erasure score* $e_t$ learned from the generating state. At attention time, erased entries contribute zero to the output but are **subtracted from the denominator**, so remaining keys recover the softmax mass that would otherwise be shared with stale entries.

The point is selectivity: unlike sliding window or linear attention, which *forget everything* past a horizon or through compression, Delta-Softmax lets the model forget *this* and nothing else.

## How it works

Given query $q$, cached keys $\{k_t\}$, values $\{v_t\}$, and learned erasure scalars $e_t \in [0, 1]$:

$$
\text{Attn}(q) = \frac{\sum_t (1 - e_t)\,\exp(q \cdot k_t)\,v_t}{\sum_t (1 - e_t)\,\exp(q \cdot k_t)}
$$

- At $e_t = 0$: entry behaves normally.
- At $e_t = 1$: entry is excluded from both numerator and denominator — mass redistributes to surviving entries without re-attention.
- $e_t$ is produced by a small head from the token's own hidden state, so erasure is content-conditional and local.

As an adapter on a frozen model, only the $e_t$ head and a light recombination layer are trained; the attention kernel changes but the base weights stay frozen.

## Why it matters

- **State for agents.** Drafts, revisions, and tool-call scratch space routinely pollute the KV cache. Erasure makes "soft deletes" first-class.
- **Long-context constant-memory scaling.** If erased entries don't need to be re-attended, the *effective* cache size stays bounded even as raw tokens grow.
- **Adapter-friendly.** Shipping as a 0.38%-parameter add-on means legacy frozen-weight deployments can get the behavior without a full retrain.

Wins over MLA/compression approaches when the issue is not memory bandwidth but *interference* — many stale-but-similar keys crowding out the live answer.

## Gotchas & tricks

- **Gate calibration.** If $e_t$ never approaches 1, the mechanism degenerates to standard attention; if it over-erases, long-dependency tasks regress. The paper reports needing careful init of the erasure head.
- **Interaction with RoPE.** Erasure is position-independent. Positional biases still apply to unerased entries unchanged.
- **Adapter vs scratch pretrain.** Gains are larger from scratch (125M–345M); the adapter mostly helps the long-context tail (LongBench v2, 262K-token state compression).

## Sources

- Paper: *Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling* — Zhang et al., 2026 — https://arxiv.org/abs/2612.20844
