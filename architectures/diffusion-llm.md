# Diffusion LLMs

*Depth — language models whose generation is iterative denoising of a block of tokens, instead of left-to-right autoregression.*

**TL;DR:** A diffusion LLM (dLLM) generates a block of $B$ tokens by running a small number of **parallel refinement steps** over the whole block, instead of sampling tokens one at a time. The forward process gradually corrupts tokens (mask them, replace with noise, or push into a continuous latent); the model learns the reverse. SC-dLLM converts an existing AR LLM into a **semi-continuous** block diffusion LM with ~1.1B extra tokens of training and matches or beats the AR initializer on seven benchmarks.

**Prereqs:** [transformer-block.md](transformer-block.md), [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../post-training/_post-training.md](../post-training/_post-training.md) · [../inference/README.md](../inference/README.md)

---

## What it is

Autoregressive LLMs factor $p(x) = \prod_t p(x_t \mid x_{<t})$ and sample left-to-right, one token per step. Diffusion LLMs factor the joint over a block differently: pick a block size $B$ (e.g. 32, 128), define a *noising* operator $q$ that corrupts the block in $T$ small steps, and train the model to reverse it one step at a time:

$$
p_\theta(x_{t-1} \mid x_t) \text{ for } t = T, T-1, \ldots, 1
$$

At generation time, start from a maximally-noised block (all masks / pure noise / random latents) and run $T$ reverse steps to produce the clean block. Then advance to the next block.

Three noising families define the sub-types:

- **Discrete-token mask diffusion** — tokens flip to a special `[MASK]`; the model fills them back in. (LLaDA, Fast-dLLM.)
- **Discrete-token categorical diffusion** — tokens flip to arbitrary vocab items; reverse learns to denoise. (SEDD, MD4.)
- **Semi-continuous diffusion** — the block of *token embeddings* is treated as a continuous vector; refinement runs in embedding space; the final clean embeddings are quantized back to tokens at block boundaries. (SC-dLLM.)

## How it works

A dLLM is usually a modified **AR transformer backbone** so pretrained AR weights can be reused. Three additions:

1. **Bidirectional attention within the diffusing block.** All $B$ tokens see each other on every step, unlike AR.
2. **Step-index conditioning.** The current denoising step $t$ is fed in (e.g. via AdaLN or a timestep embedding).
3. **Prefix caching across blocks.** Previously decoded blocks are kept fixed and attended to left-causally; only the current block is refined.

Training is a lightweight continuation of pretraining: start from an AR checkpoint, continue on the corrupted-block objective. SC-dLLM reports ~1.1B extra training tokens suffice to convert a 7B AR base, while 1.5B/7B SC-dLLMs score 46.8 / 63.89 average across seven benchmarks — beating their AR initializers and Fast-dLLM v2.

## Why it matters

- **Different compute profile at inference.** $T$ refinement steps over $B$ tokens cost $T \cdot B$ transformer calls, but parallelize across the $B$ tokens. On accelerators that waste capacity on short-context AR decode, dLLMs recover throughput.
- **Non-left-to-right generation.** The block sees itself bidirectionally, which the authors argue helps planning, coherent long-range structure, and infilling without special training.
- **Cheap conversion recipe.** A ~1% extra-training-tokens continuation converts a working AR LLM into a diffusion LLM — much cheaper than training one from scratch.
- Positions diffusion LMs as a credible alternative to AR for reasoning benchmarks, not just creative text generation.

## Gotchas & tricks

- **Block boundaries are a real bottleneck.** The model only sees previous *decoded* blocks, not previous noisy ones. Picking $B$ trades parallelism for coherence.
- **$T$ is a tuning knob, not a hyperparameter.** Fewer steps mean faster but noisier; dLLMs usually ship with a trained denoising schedule and a smaller inference-time $T$ (step-distillation).
- **KV cache is per-block.** Within a block the KV cache is rebuilt each refinement step; across blocks it's frozen like AR. Implementations have to track both.
- **Benchmark coverage still catching up.** Reasoning benchmarks (MMLU, GSM8K) are the easy case; long-form instruction following and tool-use benchmarks are less mature.
- **Semi-continuous variants need embedding quantizers.** SC-dLLM re-ties the clean embeddings to vocab logits at block boundaries; the tie must be learned carefully or the model outputs out-of-vocabulary continuations.
- **Not the same as "diffusion-decoder LM".** A classical AR LLM with a diffusion decoder on the output distribution is a different animal — dLLMs run the diffusion *in token space*, not on logits.

## Sources

- Paper: *Into the Continuum: Efficient Semi-Continuous Diffusion LLMs* (SC-dLLM) — Zhou et al., NUS, 2026 — [arXiv:2612.16310](https://arxiv.org/abs/2612.16310).
- Paper: *LLaDA: Large Language Diffusion with mAsking* — Nie et al., 2025 — masked discrete-token diffusion LLM at 8B scale.
- Paper: *Fast-dLLM* — Wei et al., 2025 — blockwise accelerated discrete-diffusion LLM; the SC-dLLM baseline.
- Paper: *Structured Denoising Diffusion Models in Discrete State-Spaces* (D3PM) — Austin et al., 2021 — discrete diffusion math.
