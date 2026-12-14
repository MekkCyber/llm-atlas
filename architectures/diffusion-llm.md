# Diffusion LLMs
*Depth — language models that generate text by iterative denoising of blocks of tokens, rather than autoregressively.*

**TL;DR:** A diffusion LLM generates a *block* of tokens in parallel, refining them over a small number of denoising steps instead of one-at-a-time autoregressive decoding. This gives throughput advantages (fewer sequential steps per block) and lets later tokens inform earlier ones within a block. Modern recipes (SC-dLLM, Fast-dLLM) **convert pretrained autoregressive LLMs** into diffusion LLMs with modest extra training (~1B tokens), sidestepping the cost of training from scratch.

**Prereqs:** [attention](../fundamentals/attention.md), [transformer-block](../architectures/transformer-block.md), [mtp](../pre-training/mtp.md)
**Related:** [multi-head-attention](multi-head-attention.md)

---

## What it is

Where an autoregressive (AR) LLM factorizes $p(x_1, \dots, x_n) = \prod_i p(x_i | x_{<i})$ and samples one token per forward pass, a diffusion LLM factorizes within *blocks*. For a block of $B$ tokens, generation runs $S$ denoising steps $(S \ll B)$ and emits all $B$ tokens at the end of the block.

Two main flavors:

- **Discrete diffusion LLMs** — blocks live in token space; each step "unmasks" or re-samples positions. Example: LLaDA.
- **Semi-continuous diffusion LLMs (SC-dLLM style)** — blocks live in a *continuous embedding* latent during denoising, and are discretized to tokens only at the end of the block. Lets refinement be smooth; final emission is discrete.

The AR→diffusion conversion recipe: keep the pretrained transformer backbone, add a short refinement head (small extra params), fine-tune on a hybrid of AR and diffusion objectives for ~1B additional tokens.

## How it works

Semi-continuous diffusion inference loop:

1. Start with a block of $B$ Gaussian-initialized latent embeddings.
2. For $s = S, S-1, \dots, 1$:
   - Run the transformer with the current latents substituted at the current block's positions (plus committed context).
   - Model predicts a refined latent block (or the velocity field in a flow formulation).
   - Add noise scaled to step $s-1$.
3. At $s = 0$, project the latents through the LM head and take argmax (or sample) to commit $B$ tokens.
4. Append the committed block to context and repeat for the next block.

Training: given a document, pick a block, add noise to that block's latents at random noise level, and teach the model to denoise. Mix with standard next-token loss so the backbone keeps its AR competence.

## Why it matters

Three wins:

- **Throughput at deploy.** $S$ denoising steps per $B$-token block ($S \approx 4$–$8$, $B \approx 32$–$64$) is strictly fewer forward passes than $B$ AR steps. At matched quality, SC-dLLM 7B reports higher throughput than its AR initializer on HumanEval+/MBPP+.
- **Bidirectional attention within a block.** Later positions in the block can inform earlier ones during refinement — not possible under strict AR factorization.
- **Cheap conversion.** You don't need to train a diffusion LLM from scratch (previously the main blocker — diffusion LLMs trained from scratch lagged their AR peers in capability). Starting from an AR base restores capability and cuts training cost by orders of magnitude.

## Gotchas & tricks

- **Confidence-threshold decoding.** At inference, you can early-commit tokens whose argmax probability clears a threshold, shortening the refinement budget on easy positions. SC-dLLM shows big throughput gains at $p = 0.9$.
- **Block size vs. quality.** Larger blocks parallelize better but need more refinement steps to converge. The sweet spot is usually $B \in [32, 64]$ at frontier scales.
- **AR skills can degrade.** If the diffusion objective dominates fine-tuning, the model loses some AR-era capability (KV-cache-based long-context generation, in particular). Mix the losses or run a short recovery phase.
- **KV cache is awkward.** Within a block, the latents aren't finalized tokens — standard KV caching doesn't apply. Across blocks it does. Inference engines need modification.
- **Scoring/reranking workflows break.** Many downstream tools assume per-token log-probs; diffusion LLMs give block-level probabilities instead. Workarounds exist but aren't drop-in.

## Sources

- Paper: *Into the Continuum: Efficient Semi-Continuous Diffusion LLMs* — Zhou et al., 2026 — arXiv:2612.16310.
- Paper: *LLaDA: Large Language Diffusion Model* — Nie et al., 2025.
- Paper: *Fast-dLLM v2* — AR-to-diffusion conversion baseline.
- Code: SC-dLLM release (homepage linked in the paper).
