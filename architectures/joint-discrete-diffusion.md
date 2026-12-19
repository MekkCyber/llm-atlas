# Joint Discrete Diffusion
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Discrete diffusion language models sample many tokens in parallel, but factorize the reverse step **independently per position**: $p(x_t | x_{t+1}) = \prod_i p(x_t^i | x_{t+1})$. This misses within-step token-token dependencies and caps quality below autoregressive. Joint Discrete Diffusion models the *joint* over currently-masked positions at each step, with a tractable parameterization that still exposes parallel decoding. Introduced by Bjerregaard & Winther (2026).

**Prereqs:** [transformer-block.md](./transformer-block.md), [../fundamentals/_tokenization.md](../fundamentals/_tokenization.md)
**Related:** [../post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md)

---

## What it is

Discrete diffusion LMs (MDLM, SEDD, Block Diffusion) corrupt text by masking and train to denoise step by step. At inference, they fill masked positions in parallel — each step decodes many tokens in one pass. This is their advantage over autoregressive. But to make parallel decoding tractable, each masked position is sampled independently given the surrounding unmasked tokens:

$$
p_\theta(x_t | x_{t+1}) = \prod_{i \in M_t} p_\theta(x_t^i | x_{t+1})
$$

where $M_t$ is the currently-masked set. This factorization ignores the fact that if position $i$ fills with "New" then position $i+1$ should probably fill with "York" — but the independent sampler can produce "New" and "Tokyo" in the same step.

## How it works

Joint Discrete Diffusion keeps the parallel-decoding structure but trains a model of the *joint* distribution over $M_t$ at each step. The paper's parameterization uses a chain-rule-like factorization internal to the step — essentially a mini-autoregressive pass over the currently-masked positions, in an order sampled per step — giving a tractable loss that matches the ELBO of the joint objective.

At inference, the model either:
- Samples from the joint via one internal autoregressive sweep over $M_t$ per step (still parallel across steps), or
- Approximates the joint by a few sweeps, trading off quality against throughput.

The training loss generalizes the discrete-diffusion ELBO; the per-step cost is modestly higher than independent sampling but much less than fully-autoregressive decoding.

## Why it matters

Discrete diffusion LMs have been chasing autoregressive on quality while keeping the parallel-decoding advantage. Independent-per-token sampling is the main quality ceiling. Joint discrete diffusion is one of the few moves that targets exactly that gap without giving up parallelism — and it's one of very few diffusion-LM papers with *principled* mechanism for the "cross-token coherence" problem.

If quality closes further against autoregressive while keeping the inference-speed advantage, diffusion LMs become a serious competitor in the long-context / parallel-decoding regime.

## Gotchas & tricks

- **Order sensitivity.** The internal autoregressive sweep's order matters; the paper samples orders at training to make the loss order-agnostic.
- **Cost knob.** Number of internal sweeps per step trades quality against throughput — the graph's not a cliff, so you can tune for the deployment.
- **Masking schedule.** Carries over from standard discrete diffusion; linear schedules work fine.
- **Backbone compatibility.** The joint parameterization slots on top of a standard transformer with a slight modification to the attention mask within a step — no new ops.
- **Not a free lunch vs. autoregressive.** On short sequences, autoregressive is still competitive and simpler; the gains show up most on longer parallelism-friendly workloads.

## Sources

- Paper: *Joint Discrete Diffusion* — Bjerregaard & Winther, University of Copenhagen / DTU, 2026 — [arXiv:2612.29437](https://arxiv.org/abs/2612.29437).
