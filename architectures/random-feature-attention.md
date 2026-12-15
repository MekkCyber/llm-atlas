# Random-Feature Linearization of Trained Attention

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Softmax attention in a trained transformer can be approximated head-by-head by **random-feature (RF) linear attention** *without fine-tuning* — but only for some heads. The 2026 analysis derives a per-head variance bound on the approximation error and uses it to characterize which heads survive training-free linearization. Verdict: a non-trivial fraction of Qwen3 heads are swappable, but the untouchable ones are concentrated in specific layers, so uniform RF linearization still breaks the model.

**Prereqs:** [multi-head-attention](multi-head-attention.md), [attention](../fundamentals/attention.md)
**Related:** [_linear-attention](_linear-attention.md), [mla](mla.md)

---

## What it is

Softmax attention cannot be factored into $Q' K'^\top$ for any linear $Q'$, $K'$, so it is quadratic in sequence length. A long line of work (Performer, FAVOR+, cosFormer, …) replaces $\exp(q \cdot k)$ with $\phi(q) \cdot \phi(k)$ for a randomized feature map $\phi$, giving linear-time attention. Normally these methods require **training from scratch** or at least fine-tuning: the trained model expects the exact softmax.

This paper studies the *training-free* case: given a model already trained with softmax attention, can you swap in an RF approximation head-by-head and keep the same quality?

## How it works

For one attention head with queries $q$ and keys $k$:

1. Choose a random feature map $\phi$ of dimension $m$ such that $\mathbb{E}_\phi[\phi(q) \cdot \phi(k)] \approx \exp(q \cdot k)$.
2. Compute the **variance** of the RF estimator for the per-head attention map on empirical $q, k$ pairs drawn from the model's own activations on a calibration set.
3. If the variance bound is below a threshold, the head is "swappable" — replace exact softmax with the RF approximation at inference. Otherwise keep softmax.

The paper derives a closed-form variance bound that depends on the magnitudes and angular distribution of $q$-$k$ pairs. Heads whose attention is diffuse (soft, high-entropy) have narrow variance and are swappable; heads whose attention is peaky (hard, low-entropy) have wide variance and must stay softmax.

Experiments on Qwen3-{4B, 8B, 14B} show the swappable/untouchable split is **layer-structured** — specific layers concentrate the untouchable heads, so a uniform RF swap across all heads of all layers still fails.

## Why it matters

- Clarifies a confusing empirical literature on "linearize a pre-trained transformer": the honest answer is that **per-head** linearization is training-free, but **model-level** linearization needs at least a selective fine-tune of the untouchable layers.
- Gives a principled, calibration-based criterion for which heads can be downgraded cheaply at inference — useful for KV-cache-constrained deployment.
- Points toward a hybrid-attention regime: most heads RF-linear (cheap, long-context friendly), a few heads softmax (quality-critical).

## Gotchas & tricks

- The variance bound is per-head per-layer per-batch: a head may be swappable on general text but not on, say, math. The calibration set must match deployment distribution.
- "Training-free" means the base weights do not change; a small learned scaling factor on $\phi$ is still allowed and improves fidelity, consistent with earlier RF-attention work.
- The method is independent of positional encoding, but RoPE's rotation changes the angular distribution of queries/keys per position, which the variance bound must account for — the paper does this explicitly.
- Works out-of-the-box only on attention; it does not address FFN or normalization. Model-level inference speedup is bounded by the share of time spent in attention (<50% at short context, much higher at long).

## Sources

- Paper: *Can We Linearize Transformers without Training? An Analysis of Random Feature Approximation for Attention Maps* — Daiki Chijiwa, Daichi Fujiki, Susumu Takeuchi, Masato Motomura — Institute of Science Tokyo, NTT — arXiv:2612.18631.
- Background paper: *Rethinking Attention with Performers* — Choromanski et al., 2021 — the FAVOR+ random-feature map these results build on.
