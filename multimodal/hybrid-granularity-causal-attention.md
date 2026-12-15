# Hybrid-Granularity Causal Attention

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** An attention mask design for conditional diffusion transformers that uses **token-level causal masking for text** and **chunk-level causal masking for image conditions** in the same sequence. The target generation is the last chunk and attends to everything; condition tokens never see the target. Combined with a $t = 0$ modulation on all prefix tokens, the prefix keys and values are **identical across all denoising steps**, so a static prefix KV cache replaces what would otherwise be full prefix recomputation per step — a 6.7× end-to-end speedup in Qwen-Image-2.1.

**Prereqs:** [attention](../fundamentals/attention.md), [multi-head-attention](../architectures/multi-head-attention.md), [transformer-block](../architectures/transformer-block.md)
**Related:** [latent-aligned-rgba-vae](latent-aligned-rgba-vae.md), [mla](../architectures/mla.md)

---

## What it is

Standard diffusion-transformer conditioning concatenates text and image-condition tokens into one sequence with **bidirectional attention everywhere**. That's correct but leaves KV-caching money on the table: every denoising step recomputes K and V for the whole condition prefix, even though the condition hasn't changed.

Hybrid-granularity causal attention makes the prefix cache valid by combining two masking granularities:

- **Text tokens** — standard token-level causal masking (each text token attends to earlier text tokens only).
- **Image chunks** — the K image latents of each conditioning image are grouped into one chunk; attention is **bidirectional within a chunk** but **causal across chunks**. Chunk $j$ sees chunks $< j$ in full; it does not see later chunks.
- **Target image** — appended last as its own chunk; attends to the entire condition sequence but **no condition token attends to the target**.

With that mask, the condition prefix's attention output does not depend on the target or on the denoising step — it depends only on condition content. Under the right modulation (see next), its K/V are the same at every step.

## How it works

For a sequence $\mathcal{C} = [u \,;\, z_1, \ldots, z_K \,;\, c]$ — system prefix $u$, input image latents $z_i$, user prompt $c$ — and target latent $x_t$:

1. **Within chunk** (each $z_i$ is one chunk; $u$ and $c$ are sequences of tokens):
   $$ A_{\text{intra}}(q, k) = \mathrm{softmax}(q \cdot k^\top) \quad \text{(bidirectional)} $$
2. **Across chunks**: chunk $j$ receives attention from chunks $\le j$ only.
3. **Target**: $x_t$ is chunk $K+1$; it attends to everything in $\mathcal{C}$ and to itself (bidirectionally within target).

The **$t = 0$ prefix-modulation trick**: diffusion transformers use adaLN or FiLM to modulate layer-norm by the denoising timestep $t$. If the prefix tokens are always modulated with a **fixed** $t = 0$ regardless of the actual denoising step, the prefix's K/V projections produce the same values at every step. Only the target chunk's K/V change with $t$.

Consequence: the first denoising step computes K, V for the whole sequence; subsequent steps only compute K, V for the target chunk and reuse the cached prefix K/V. Prefix size is dominated by the $K$ reference images, so the saving is huge when $K$ is large.

## Why it matters

- Turns conditional diffusion into **autoregressive-style serving**, where the expensive conditioning is paid once and amortized across all denoising steps.
- **6.7× end-to-end speedup** reported in Qwen-Image-2.1 at 1024×1024 generation with eight 1024×1024 reference images, on H800 at 40 steps.
- Opens a cheap path to **long multi-reference editing** — the per-reference cost is paid once, not per step.
- Composes with sparse-attention and MLA-style KV compression — the cache structure is unchanged; it is just populated once instead of every step.

## Gotchas & tricks

- The $t = 0$ modulation is essential. If prefix layer-norms are modulated with the real $t$, the prefix K/V change per step and the cache is invalid.
- Chunk-level causal order has to be stable. Reordering input images invalidates the cache; the paper's sequence is $[u \,;\, z_1, \ldots, z_K \,;\, c]$ with fixed slot semantics.
- The target chunk sees everything, but the condition sees only itself (plus earlier chunks). This directional asymmetry is deliberate: cross-chunk influence from target → condition would make the cache invalid.
- Measurement-dependent speedup: Qwen-Image-2.1's ablation reports different speedup numbers (6.7× vs ~1.9×) on different benchmarks. The large number is for many reference images; a single-image setup is less dramatic.
- Not yet used for video; applying the same mask to spatiotemporal DiTs is plausible but untested.

## Sources

- Paper: *Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model* — Qwen team, Alibaba — arXiv:2612.18943. Section introducing the hybrid-granularity causal attention and $t=0$ prefix caching.
- Background: *Scalable Diffusion Models with Transformers (DiT)* — Peebles & Xie, 2023 — the adaLN conditioning used for the prefix $t=0$ trick.
