# NoPE — No Positional Encoding (and why it still works)

*Depth — Transformers without explicit position signal, and the BOS-attention mechanism they rely on.*

**TL;DR:** NoPE (No Positional Encoding) is a design choice: train a decoder-only Transformer with no RoPE, no sinusoidal, no ALiBi — nothing position-dependent injected into the forward pass. Despite this, trained NoPE decoders *do* learn absolute position. The mechanism, identified by Avitan et al. 2026, is the **attention weight on the beginning-of-sequence (BOS) token**: as a token moves right in a causal sequence, more context tokens compete for attention mass, so BOS's share mechanically shrinks. The model exploits this shrinking share as a soft absolute-position scalar, picked up in the second layer. NoPE is used in hybrid Mamba/attention stacks and some long-context experiments; this mechanism explains why it works at all.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md), [../fundamentals/_positional-encoding.md](../fundamentals/_positional-encoding.md)
**Related:** [../fundamentals/rope.md](../fundamentals/rope.md) · [../interpretability/README.md](../interpretability/README.md)

---

## What it is

NoPE is the family of autoregressive Transformers that do **not** add any position signal — no sinusoidal embedding at the input, no RoPE on Q/K, no ALiBi/T5 bias on attention logits. The causal mask is the only position-dependent structure. Empirically, NoPE decoders can learn language modeling, with some evidence of better length extrapolation than RoPE in specific regimes. Their existence has been a minor puzzle because attention is permutation-equivariant — so where does the position information come from?

The Avitan et al. 2026 paper gives a concrete circuit-level answer: a **directional mechanism** based on BOS-token attention that emerges reliably in two layers of trained decoders.

## How it works

The mechanism:

1. **BOS is in every receptive field.** Causal attention means position $t$ can attend to all tokens in $[0, t]$. The BOS token at position 0 is therefore visible from every later position.
2. **Attention mass is finite.** Softmax normalizes attention weights to sum to 1 per query. As more tokens compete for that mass with increasing position, the per-token share (including BOS's share) tends to shrink.
3. **BOS's share decays monotonically with position.** In trained NoPE decoders, BOS consistently captures a position-dependent share of attention — large near position 1, smaller at later positions.
4. **The second layer reads the signal.** Layer 1 computes attention to BOS; layer 2 reads the layer-1 output's BOS-attention magnitude and converts it into an internal position scalar used downstream.

The paper confirms this mechanism in three trained decoders (two trained on a position-prediction objective, one on language modeling) via:

- **Measurement**: BOS-attention share vs. position correlates near-perfectly with the model's internal position estimate.
- **Intervention**: removing or ablating BOS attention causes positional tracking to collapse; the model loses its ability to predict position.

The mechanism is directional (grows monotonically in one direction, i.e. left-to-right), which gives it the "directional mechanism" name. It is not a precise position *index* — it's a soft scalar — but it is enough to break permutation equivariance.

## Why it matters

- **Explains the empirical result.** NoPE decoders work. Prior explanations were hand-wavy ("attention sinks absorb position somehow"). This is a concrete, measurable, interventionally-validated circuit.
- **Unifies NoPE with attention-sink phenomena.** Register tokens, BOS, "attention sinks" from the long-context literature are all variations on the same trick: a near-constant target that attention mass flows into and whose weight is informative.
- **Constrains architecture choices.** NoPE depends on BOS (or something like it). Remove the BOS and the position signal vanishes. Hybrid architectures that use NoPE in parts (some Mamba/attention mixes) rely on the presence of a global sink.
- **Interpretability-first.** The result is a template: measure, intervene, confirm. Clean example of mechanistic interpretability answering a practical architectural question.

## Gotchas & tricks

- **Not a replacement for RoPE in general.** NoPE's position signal is a coarse scalar; RoPE encodes signed, high-precision relative distances. For tasks requiring sharp relative-position reasoning, RoPE still wins.
- **Hybrid stacks only.** NoPE is most useful in hybrid Mamba/SSM + attention stacks, where the SSM carries position and attention is stateless. Pure NoPE decoders rarely out-compete RoPE at matched compute on standard benchmarks.
- **Remove BOS at your peril.** The mechanism assumes BOS (or a similar global token) is always at position 0. Dropping it, moving it, or injecting system prompts before it may degrade position tracking.
- **Fine-tuning on short contexts can't preserve long-range position.** The BOS signal attenuates slowly; if you only fine-tune on short sequences, the long-range calibration of the mechanism may drift.

## Sources

- Paper: *Position Without Positional Embeddings: A Directional Mechanism in NoPE Transformers* — Avitan, Nachum, Elazar, Goldberg, 2026 — [arXiv:2612.41896](https://arxiv.org/abs/2612.41896)
- Paper (related, prior): *The Impact of Positional Encoding on Length Generalization in Transformers* — Kazemnejad et al., 2023 — original NoPE analysis.
- Related: attention-sink / register-token literature (StreamingLLM, Darcet et al.).
