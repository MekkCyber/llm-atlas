# Theta — Foundation Model of Neural Networks
*Depth — a family of transformer autoencoders pretrained on raw neural-network weights.*

**TL;DR:** Treat NN weights themselves as the input modality. Theta is a family of **transformer autoencoders (200M, 1B, 3B)** pretrained on **170B weight tokens** from ~50K open-weight models (curated from 3.2M on Hugging Face). With a pure reconstruction objective it compresses weights **2×** into a smooth latent space and emerges with three capabilities out of the box: (i) embedding arbitrary models, (ii) reconstruction and refinement of given weights, (iii) latent optimization over models. Scaling laws hold — bigger Theta beats more tokens at matched compute.

**Prereqs:** [interpretability README](README.md)
**Related:** [pre-training/model-souping](../pre-training/model-souping.md), [fundamentals/attention](../fundamentals/attention.md)

---

## What it is

A **foundation model over the weight space of other neural networks**. Prior weight-space learning attempts worked at tiny scale (MLPs, small CNNs) and were brittle to permutation symmetries. Theta attempts the same at LLM scale: 170B tokens of *weights* across 50K pretrained models, encoded by a transformer autoencoder and decoded back into functional parameter tensors.

The claim is that the learned latent space is useful beyond compression — you can embed models for downstream search, refine corrupted weights, and optimize over the latent to search for weights with desired properties.

## How it works

- **Tokenization.** Weight tensors are chunked into fixed-size tokens (details in paper) with a positional convention that respects tensor shape and layer index. Permutation symmetries are handled at the tokenizer / loss level.
- **Backbone.** A transformer encoder maps weight tokens → latents. A decoder maps latents back → weights. Trained with reconstruction loss only.
- **Dataset.** 50K open-weight models hand-curated from 3.2M Hugging Face models; 170B weight tokens total — large enough that scaling behavior is visible.
- **Scaling.** Three sizes (200M, 1B, 3B); larger models reconstruct better and generalize better at matched compute, and extra parameters outvalue extra tokens.

Emergent capabilities from pure reconstruction:

1. **Embedding.** Encode any model to a latent vector for retrieval / similarity.
2. **Reconstruction / refinement.** Round-trip corrupted or partially-known weights to produce functional parameters.
3. **Latent optimization.** Gradient-walk the latent space toward a target behavior and decode back to weights.

## Why it matters

- **Weight-space interpretability frontier.** If weights have learnable structure at scale, we can study *families* of models rather than individual ones — a different lens than probing a single network.
- **Generalizes model souping.** Linear averaging in parameter space works surprisingly often; Theta's latent is a *learned* smoothing of that space, with (claimed) nicer geometry.
- **Amortized architecture / weight search.** If latent optimization reliably decodes to functional weights, the next-token-prediction-over-weights paradigm opens.

## Gotchas & tricks

- **Scope.** The 50K models skew open-weight (small-to-mid scale); generalization to frontier-scale models (hundreds of B of params) is unproven and likely hard — token count grows with model size.
- **Permutation symmetries.** How the tokenizer handles layer-neuron permutations materially affects what the latent space captures; the paper's choice is one of several possible, and alternatives may matter for interpretability claims.
- **Reconstruction ≠ functionality.** A decoded weight tensor that round-trips well under L2 may still be a worse model than the original in function; the paper discusses metrics but this is an ongoing gap in weight-space work.

## Sources

- Paper: *Theta: A Foundation Model of Neural Networks* — Weight Space Labs / Mila / U. St. Gallen, 2026 — https://arxiv.org/abs/2612.25075
