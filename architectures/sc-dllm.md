# Semi-Continuous Diffusion LLM (SC-dLLM)
*Depth — converting an autoregressive LLM into a block-wise diffusion decoder that refines continuous token representations, with cheap post-training.*

**TL;DR:** SC-dLLM adapts a pretrained AR LLM into a diffusion-style decoder that operates on **blocks** of tokens. Each block starts fully masked, is refined in continuous representation space, and confident predictions are committed as discrete tokens. The conversion for a 7B model uses about 1.1B extra training tokens — roughly 1/41 of the ELF budget — and outperforms both the AR starting model and prior diffusion LMs.

**Prereqs:** [transformer-block.md](transformer-block.md), [../post-training/_post-training.md](../post-training/_post-training.md)
**Related:** [../inference/README.md](../inference/README.md)

---

## What it is

Discrete diffusion LMs swap tokens iteratively; fully continuous diffusion LMs run the whole denoising stack in latent space and read out tokens only at the end. SC-dLLM sits between the two: the **input and output** are discrete tokens (reusing the AR model's embedding and softmax), but the **refinement loop inside a block** happens on continuous representations.

The result is a conversion recipe: take a strong AR checkpoint, train it with a small budget on masked + continuous intermediates + clean context, and you get a parallel block decoder with strictly better scores on code, math, instruction following, and knowledge QA.

## How it works

At generation time, the model processes blocks of size $B$ sequentially, left-to-right. Within a block:

1. Initialize all $B$ positions as `[MASK]`.
2. Forward pass yields per-position hidden states and logits.
3. **Confident positions commit** — top-p or threshold criterion — and their predicted tokens are fixed.
4. **Uncommitted positions refine** in continuous space: their hidden states, not their tokens, are updated for the next pass.
5. Repeat until all positions commit or an iteration cap is hit.
6. Move on to the next block, with committed tokens from previous blocks visible as left context.

Training mixes three input types the decoder may face at generation: pure mask inputs, intermediate continuous states, and clean-token left context. The cheap conversion budget is possible because the base AR representations transfer directly.

## Why it matters

- **Parallel within a block** — ~2–4× faster than AR at matched quality, and sometimes faster than Fast-dLLM v2 at higher accuracy.
- **Reuses AR training.** No pretraining from scratch; take any AR LLM and convert for the price of one small post-training pass.
- 7B scores: **63.89 overall** across seven benchmarks, beating both the AR start and Fast-dLLM v2, and beating Fast-dLLM v2 on HumanEval Plus and MBPP Plus while running faster.
- Brings diffusion-LM ideas within reach of any team that already has an AR checkpoint.

## Gotchas & tricks

- Block size $B$ trades parallelism against commit error: too large and uncommitted positions interfere with each other.
- The confidence threshold matters more than iteration count — aggressive thresholds accelerate but hurt code.
- Semi-continuous means the softmax/embedding weights are reused; freezing them during conversion is the cheapest-quality choice.
- Tooling: KV-cache style tricks still apply across blocks but not inside a block.

## Sources

- Paper: *Into the Continuum: Efficient Semi-Continuous Diffusion LLMs* — Zhou et al., 2026 — [arXiv:2612.16310](https://arxiv.org/abs/2612.16310)
- Related: Fast-dLLM v2, ELF (discrete and continuous diffusion-LM baselines).
