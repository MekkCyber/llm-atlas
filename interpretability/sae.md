# Sparse Autoencoders (SAEs)
*Depth — unsupervised feature decomposition of LLM activations.*

**TL;DR:** A Sparse Autoencoder (SAE) is a one-hidden-layer autoencoder trained on activations drawn from a frozen LLM, with a sparsity penalty forcing most hidden units to be inactive on any given token. The hidden units ("features") are much wider than the model's hidden dimension and tend to correspond to monosemantic, human-interpretable concepts — making them the leading tool for mechanistic interpretability of modern LLMs.

**Prereqs:** [attention](../fundamentals/attention.md), [transformer-block](../architectures/transformer-block.md)
**Related:** [sae-feature-labeling](sae-feature-labeling.md), [scheming](../safety/scheming.md), [alignment-faking](../safety/alignment-faking.md)

---

## What it is

An SAE takes a residual-stream activation $x \in \mathbb{R}^d$ at some layer of a frozen LM and encodes it as

$$ f = \sigma(W_{enc} x + b_{enc}), \quad \hat{x} = W_{dec} f + b_{dec} $$

where $f \in \mathbb{R}^D$ with $D \gg d$ (typical blowup 8×–64×). Training minimizes $\|x - \hat{x}\|^2$ plus a sparsity penalty — originally L1 on $f$, now usually TopK (keep only the $k$ largest activations) or JumpReLU. On a well-tuned SAE, each $f_i$ fires on a small, coherent slice of tokens and the firing pattern is interpretable.

## How it works

Training loop:

1. Stream activations from a pretrained LM at a chosen hook point (residual stream pre/post-MLP, attention output). Freeze the LM.
2. Shuffle activation buffers across sequences so the SAE doesn't overfit to local context.
3. Minimize $L = \|x - \hat{x}\|^2 + \lambda \cdot s(f)$ where $s$ is the sparsity term.
4. Resample dead features periodically — any $f_i$ that hasn't fired for $N$ batches gets reinitialized toward a high-loss example.
5. After training, label features: feed the highest-activating tokens for each $f_i$ into an LLM and ask it to describe the pattern (see [sae-feature-labeling](sae-feature-labeling.md)).

Variants:

- **L1 SAE** — classic penalty, suffers from "activation shrinkage" (features fire at too-low magnitude).
- **TopK SAE** — hard-threshold the activations, keep top $k$. Fixes shrinkage; need to choose $k$.
- **JumpReLU / Gated SAE** — learnable thresholds per feature. Modern default at Anthropic / DeepMind.
- **Matryoshka SAE** — nested sparsity levels in one model; gives a free sweep over dictionary size.

## Why it matters

Pre-SAE mech-interp relied on manually constructed probes or circuits over polysemantic neurons. SAEs scale: you can train one on every layer of a frontier model, label the features automatically, and then use them as a basis to *steer*, *attribute*, and *audit* behavior. They are the only known decomposition that is simultaneously unsupervised, interpretable by humans, and scalable to frontier-model activations.

## Gotchas & tricks

- **Reconstruction isn't everything.** An SAE can reconstruct activations well while producing uninterpretable features. The real quality metric is downstream (feature labels pass, steering works, circuit analysis clean) — not the reconstruction loss.
- **Dead features eat capacity.** If 30%+ of features never fire, your effective dictionary is smaller than you think — always track dead-feature rate.
- **Feature splitting.** Train a wider SAE on the same model and existing features split into finer sub-features. There's no "canonical" set; width is a hyperparameter.
- **Cross-layer superposition.** Features at different layers can encode the same concept differently; don't assume a feature at layer 15 has a clean counterpart at layer 20.
- **Reconstruction gap.** Even good SAEs lose a few percent of LM loss when inserted inline. Factor this into any downstream experiment.

## Sources

- Paper: *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning* — Anthropic Transformer Circuits, 2023.
- Paper: *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet* — Anthropic, 2024.
- Paper: *Sparse Autoencoders Find Highly Interpretable Features in Language Models* — Cunningham et al., 2023.
- Paper: *Gated SAEs* — Rajamanoharan et al., DeepMind, 2024.
- Paper: *CAFE: Cost-efficient Agentic Explanation of SAE Features* — Han et al., 2026 — arXiv:2612.17119.
