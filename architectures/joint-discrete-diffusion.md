# Joint Discrete Diffusion (low-rank CRF decoding head)
*Depth — a tiny pairwise-transition head retrofitted onto frozen diffusion LMs so the decoder models joint token distributions instead of independent marginals.*

**TL;DR:** Discrete-diffusion language models predict independent marginals at each masked position. That drops joint coherence: two positions whose correct tokens co-vary are decoded as if they were independent. Joint Discrete Diffusion (Bjerregaard & Winther, 2026) glues a *~100k-parameter linear-chain CRF head* onto the frozen backbone's logits, with low-rank pairwise transitions and a "reveal-all" training objective. It matches or beats native decoding at half the number of denoising steps with ~1.9× throughput.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../inference/README.md](../inference/README.md)

---

## What it is

Diffusion language models (DLMs) iteratively unmask tokens: each denoising step predicts, for every masked position, a token distribution conditioned on the current partially-unmasked sequence. Standard DLM decoders predict these distributions *independently* per position. When positions are correlated (agreement, coreference, syntactic role) the independent-marginal product is a poor factorization of the true joint.

This paper doesn't retrain the backbone. It adds a small structured decoder — a linear-chain CRF whose transitions are low-rank — that reads the backbone's per-position logits and produces a joint over the still-masked positions. The CRF head is trained against a "reveal-all" objective where it must model the full joint distribution of the masked block.

## How it works

Let the backbone emit, at each denoising step, position-wise logit vectors $\ell_i \in \mathbb{R}^V$ over vocabulary $V$ for each masked index $i$. The CRF head adds a pairwise score $\psi(y_i, y_{i+1})$ via two low-rank factors $U, W \in \mathbb{R}^{V \times r}$:

$$
\psi(y_i, y_{i+1}) = U_{y_i}^\top W_{y_{i+1}}
$$

with $r$ in the single digits. The joint score for a chain of candidate tokens over the masked positions is

$$
\log p(y_{1:n}) \propto \sum_i \ell_i[y_i] + \sum_i \psi(y_i, y_{i+1})
$$

Training uses the *reveal-all* objective: pick a mask pattern, condition the backbone, and have the CRF head maximize the joint likelihood of the entire masked block (rather than per-position losses). Backbone weights are frozen.

Inference uses Viterbi or beam search over the chain, which is cheap because $r$ is small. The number of denoising steps can be cut roughly in half because each step now commits to a *coherent* multi-token block rather than independent samples that may need to be revised later.

## Why it matters

- **Training-free for the backbone.** No DLM pretraining is re-run. Any frozen diffusion LM gains joint-coherence without touching its weights.
- **Decoder-level structure at negligible cost.** A ~100k-parameter CRF head against a 7B-class DLM is <0.001% of parameters.
- **Direct inference speedup.** ~1.9× throughput and ~half the denoising steps, reported across four backbones.
- **Makes diffusion LMs more AR-competitive.** Diffusion LMs are increasingly pitched as the fast alternative to autoregressive decoding; the joint-marginal gap has been a known weakness, and this is the first cheap retrofit that closes it meaningfully.

## Gotchas & tricks

- **Discrete diffusion LM is itself a young area.** The atlas does not yet cover the parent concept; this depth file assumes the reader knows what a mask-predict DLM is. See the paper's related work.
- **CRF rank matters.** Too low ($r=1$) collapses to a near-independent model; too high adds parameters and training cost. Single-digit $r$ is the paper's sweet spot but may need sweeping per backbone.
- **Linear chain only.** Pairwise structure captures adjacent correlations; longer-range joint structure (agreement across a sentence) still rides on the backbone's attention and is not re-captured here.
- **Gains vary by task.** Human preference and code/math improve clearly; open-ended generation gains are smaller.

## Sources

- Paper: *Joint Discrete Diffusion* — Bjerregaard, Winther, University of Copenhagen / DTU, 2026, [arXiv 2612.29437](https://arxiv.org/abs/2612.29437). Reports four backbones, ~100k-parameter head, ~1.9× throughput.
