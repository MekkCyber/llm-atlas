# SAE Feature Labeling
*Depth — using LLMs to attach natural-language descriptions to SAE features.*

**TL;DR:** After training a Sparse Autoencoder, each feature is a direction in activation space — informative but unlabeled. Feature labeling uses an LLM explainer to generate a short natural-language description of what each feature fires on, so humans can navigate the hundreds of thousands of features in a modern SAE. The modern recipe is *agentic* — iteratively refine the description until it predicts activations well on held-out tokens.

**Prereqs:** [sae](sae.md)
**Related:** [scheming](../safety/scheming.md), [alignment-faking](../safety/alignment-faking.md)

---

## What it is

A pipeline turning raw feature activations into labels:

1. For each feature $f_i$, collect its top-K activating examples (sequences where $f_i$ fires hardest) and some random non-activating ones.
2. Ask an **explainer LLM** to propose a short description ("fires on dates in the 1800s", "fires on function signatures with default args").
3. Ask a **simulator LLM** to predict, for new tokens, how strongly $f_i$ would fire given the description.
4. Score description quality by correlation with ground-truth activations. Refine the description and loop.

Modern pipelines run many refinement rounds and are expensive — labeling the SAEs for Claude 3 Sonnet cost millions of tokens' worth of LLM calls.

## How it works

The basic single-round baseline is cheap: show the explainer top-K activations, get a one-sentence label, stop. It produces many wrong or vague labels.

Iterative refinement (e.g. **CAFE**) adds:

- **Refinement loop.** Each round, the explainer sees the current description + the worst-explained examples and proposes an improved description.
- **Stagnation detection.** Track how much the description changes round-over-round. When refinement stagnates (edit distance / semantic similarity below a threshold), stop early rather than burning the full budget.
- **TokenChange verification.** For the final candidate, intervene on the feature (zero it or amplify it) and check the predicted next-token change against the description. A good description predicts the ablation effect; a bad one doesn't.

CAFE reports substantially lower token consumption than fixed-budget iterative baselines at matched explanation quality.

## Why it matters

SAE feature labeling is the bottleneck in scaling mech-interp to frontier models. A production SAE can have 1M+ features; labeling them with a fixed-budget iterative pipeline at frontier-model token prices costs more than training the SAE itself. Smarter stopping and verification directly compress the critical-path cost of interpretability research.

## Gotchas & tricks

- **Top-K bias.** If you only show the explainer the top-K activations, descriptions overfit to those. Always include mid-range and non-activating examples.
- **Polysemantic features.** Not every feature is monosemantic — some genuinely fire on two unrelated concepts. A good labeler should return a disjunctive description, not a forced single label.
- **Explainer ≠ simulator.** Use different models (or at least different prompts) for the two roles to avoid self-confirmation bias.
- **Stagnation can trigger too early.** Early-stop thresholds are sensitive — tune them on a held-out set of features with known labels.
- **TokenChange needs a clean ablation.** If the ablation also knocks out downstream features (cross-feature interactions), the token-change signal is noisy.

## Sources

- Paper: *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet* — Anthropic, 2024 — large-scale labeling pipeline.
- Paper: *Language models can explain neurons in language models* — Bills et al., OpenAI, 2023 — original iterative explainer/simulator framework.
- Paper: *CAFE: Cost-efficient Agentic Explanation of SAE Features via Stagnation-aware Early Stopping* — Han et al., 2026 — arXiv:2612.17119.
