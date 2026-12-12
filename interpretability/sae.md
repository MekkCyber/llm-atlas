# Sparse Autoencoders (SAEs)

*Depth — unsupervised dictionary learning on LLM activations to recover monosemantic features.*

**TL;DR:** An SAE is a shallow autoencoder trained on activations from a layer of a frozen LLM. Its hidden layer is **massively wider than the model's residual stream** (×8 to ×64) and **sparsity-constrained** so that only a handful of hidden units fire on any given token. The surviving hidden units behave like *interpretable features* — "the first-person pronoun feature", "the Golden Gate Bridge feature" — and the decoder weights act as directions in activation space that can be probed and steered.

**Prereqs:** [../architectures/transformer-block.md](../architectures/transformer-block.md)
**Related:** [README.md](README.md) · [../safety/sandbagging.md](../safety/sandbagging.md)

---

## What it is

A frozen LLM is forward-run on a large corpus; the residual-stream activations at a chosen layer are collected as a dataset $\{x_t \in \mathbb{R}^d\}$. The SAE is a single hidden-layer autoencoder

$$
h = \sigma(W_{\text{enc}} x + b_{\text{enc}}), \quad \hat x = W_{\text{dec}} h + b_{\text{dec}}
$$

with hidden width $k \gg d$ (typical: $k = 2^{14}$ to $2^{20}$, $d = $ model width). The training loss is reconstruction MSE **plus** a sparsity penalty that forces $h$ to be nearly zero everywhere.

The point isn't the reconstruction — it's that the trained encoder gives a human-inspectable basis for activations. Each of the $k$ hidden units is called a **feature**, and empirically most features are **monosemantic**: they fire on one coherent concept across the corpus.

## How it works

Three dominant sparsity regimes:

- **L1-SAE** — penalty is $\lambda \|h\|_1$ with ReLU on $h$. Simple, sensitive to $\lambda$.
- **Top-k SAE** — $h$ is a hard top-k operation: keep the largest $k$ pre-activations, zero the rest. No $\lambda$ to tune; sparsity is set directly.
- **JumpReLU / BatchTopK / Gated** — later variants that soften top-k or decouple the "is this feature on" gate from "how strongly".

A trained SAE is evaluated on three axes: **reconstruction** (how much of the model's behaviour survives swapping $x$ for $\hat x$), **sparsity** ($L_0$ of $h$), and **interpretability** (does an auto-labeller agree with a human on what each feature means). Feature labeling itself is now an agentic LLM loop — see [agentic-feature-explanation.md](agentic-feature-explanation.md).

Once trained, each feature direction $W_{\text{dec}}[:, i]$ can be **added back** to the residual stream to steer the model, or ablated to measure the feature's causal role.

## Why it matters

- The first viable unsupervised recipe for decomposing superposed polysemantic LLM activations into roughly monosemantic components.
- Gives a concrete substrate for mechanistic interpretability, activation steering, and alignment-oriented auditing at frontier scale (Anthropic's "Scaling Monosemanticity" shipped SAEs for Claude 3 Sonnet).
- Dramatically changes what "look inside the model" means in practice: no longer probes for a pre-specified concept, but a dictionary you query.

## Gotchas & tricks

- **Dead features.** Many features never fire after training; standard training loops resample dead units from under-represented residuals.
- **Feature splitting.** As $k$ grows, broad features split into many narrow ones. There's no canonical "right" width — pick for your downstream task.
- **Reconstruction–sparsity Pareto front.** Moving along the front changes both feature count and feature quality; compare SAEs at matched $L_0$.
- **Training cost is non-trivial.** An SAE on a 70B model's residual stream at ×16 width has hundreds of billions of parameters of its own, trained on terabytes of activations.
- **Causal verification beats correlational naming.** A feature that *correlates* with a concept isn't the same as one that *causes* behaviour linked to it. Ablation / steering experiments are the standard sanity check.
- **Per-site, per-layer.** An SAE is trained for a specific layer and site (residual / attn-out / MLP-out). Features don't transfer across layers.

## Sources

- Paper: *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning* — Bricken et al., Anthropic, 2023.
- Paper: *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet* — Templeton et al., Anthropic, 2024.
- Paper: *Scaling and evaluating sparse autoencoders* — Gao et al., OpenAI, 2024 — introduces top-k SAEs.
- Paper: *Cost-efficient Agentic Explanation of SAE Features via Stagnation-aware Early Stopping* (CAFE) — Han et al., 2026 — [arXiv:2612.17119](https://arxiv.org/abs/2612.17119).
