# Counterfactual Lexical Basis (CLB)
*Depth — a training-free alternative to sparse autoencoders for decomposing LM activations into interpretable directions.*

**TL;DR:** Substitute one word for another in natural text and record the *shift* in the LM's hidden state; those counterfactual shifts generalise across contexts and double as *named directions* in the residual stream. CLB takes a collection of such word-substitution directions as a basis and encodes model states as sparse combinations of them. No autoencoder to train. The resulting features come interpretable by construction (each direction is labelled with the word it corresponds to).

**Prereqs:** [README.md](README.md), [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../safety/alignment-faking.md](../safety/alignment-faking.md)

---

## What it is

A method for decomposing a Transformer's residual stream into sparse, labelled features — the same role sparse autoencoders (SAEs) play — but built from word-replacement counterfactuals in the frozen model, with no SAE weights to train.

## How it works

1. **Harvest counterfactual directions.** For each basis word `w` (e.g. `"doctor"`), run the LM on many contexts with and without `w` substituted in, record the residual-stream delta averaged over contexts. This delta is a direction *named* `w`.
2. **Form the basis.** Stack these directions into a matrix `B`. Rows are named by their anchor word.
3. **Encode a state.** For any residual-stream activation `h`, solve a sparse projection `h ≈ B · a` (e.g. via LARS / OMP / soft-thresholding) to get sparse coefficients `a` — one coefficient per labelled direction.
4. **Downstream uses.** Reconstruction (does `B · a` match `h`?); language-modeling comparison (do predicted tokens from `B · a` match originals?); causal steering (add `α · b_w` to `h` and observe behaviour).

## Why it matters

- **No SAE training.** Sparse autoencoders are expensive and their features are post-hoc labelled; CLB directions are labelled by construction.
- **Causally faithful.** CLB-based swaps reproduce most true-residual flips in Gemma-2-2B and Llama-3.1-8B, so the basis is more than decorative.
- **Comparable to or better than public SAEs.** Matches or beats many Gemma Scope / Llama Scope checkpoints on reconstruction and LM-comparison metrics, and beats trained residual SAEs on GPT-2 disambiguation tasks.
- Cheap enough to iterate on basis selection per task.

## Gotchas & tricks

- The basis is as good as its words — poor coverage over target concepts yields poor reconstruction.
- Sparsity in the projection is a tuning knob; too sparse and the basis under-fits, too dense and interpretability degrades.
- Counterfactual directions are averaged over contexts, so context-dependent senses of a word get smeared — handle polysemy by using multiple context-specific anchors per word.
- Larger models have not yet been stress-tested at scale; the paper evaluates GPT-2 Small, Gemma-2-2B, and Llama-3.1-8B.
- Does not replace SAEs for *finding* unknown features — it is a labelled basis, not a discovery tool.

## Sources

- Paper: *Words as Coordinates: Replacing Sparse Autoencoders with Counterfactual Lexical Bases* — Shu, 2026 — [arXiv:2612.09835](https://arxiv.org/abs/2612.09835)
