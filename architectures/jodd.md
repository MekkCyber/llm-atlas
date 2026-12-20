# Joint Discrete Diffusion (JoDD)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Discrete diffusion LMs decode many masked tokens in parallel, but factor them independently — so quality collapses at low step counts. JoDD attaches a tiny (~72k–135k-parameter) linear-chain CRF head to a **frozen** diffusion backbone, giving exact joint distributions over masked positions with tractable normalization, marginalization, and sampling. A "reveal-all" training objective scores every masked position at once rather than a random subset.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [transformer-block.md](./transformer-block.md)

---

## What it is

Masked discrete diffusion language models (MDLM, Dream, iLLaDA, Duo) generate text by starting from an all-masked sequence and iteratively unmasking tokens. At each step the backbone outputs independent softmax distributions over each masked position, and the sampler draws each position independently. That factorization is the central weakness: the joint distribution over K masked tokens is approximated by the product of K marginals, which breaks down when the correct tokens are correlated (e.g. verb-subject agreement, multi-token entities).

Fewer sampling steps → each step must commit more tokens at once → factorization hurts quality more. In the one-step limit the model samples from a product of marginals, which is almost always wrong.

## How it works

JoDD attaches a linear-chain CRF head:

$$
p(y_1,\ldots,y_K\mid x) \propto \prod_{k=1}^{K-1} \psi_k(y_k, y_{k+1}; x),
$$

where $\psi_k$ is a pairwise transition factor computed from the frozen backbone's hidden states at positions $k$ and $k{+}1$.

Two design choices make this cheap and parallel-friendly:

1. **Low-rank, context-dependent transitions.** Each $\psi_k$ is parameterized as a low-rank product $U_k V_k^\top$, where $U_k, V_k$ come from a tiny linear map of the backbone's hidden states. 72k–135k trainable parameters total.
2. **Reveal-all training objective.** Standard discrete-diffusion training randomly masks a subset of tokens and supervises them. JoDD scores *every* masked position in the batch at once, which matches the inference-time use (many tokens revealed per step) and gives a stronger signal per example.

Because the chain is linear, forward-backward over the CRF is O(K·r²) for low-rank r, cheap vs the backbone forward.

## Why it matters

- **Drop-in on frozen backbones.** One head trained once beats native decoding across iLLaDA, Dream, MDLM, and Duo at half the steps, with ~1.9× throughput and matched token entropy.
- **Human preference win.** A blinded human study on iLLaDA preferred JoDD over a finetuned model running 1.7× slower, and over other joint-decoding approaches.
- **Transfers to code and math.** One shared head matches finetuned accuracy ~1.2× faster.
- Fixes the core structural weakness of masked diffusion LMs without touching the base model — the cleanest diffusion-LM throughput win to date.

## Gotchas & tricks

- **Linear-chain structure is deliberate.** Higher-order CRFs would model longer-range correlations but lose the forward-backward tractability.
- **Reveal-all needs backbone-stable hidden states.** Freeze the backbone; joint training can destabilize if the head's gradients leak back.
- **Token-entropy matching is a quality proxy.** The paper reports matched entropy at halved steps — that's the practical headline, not log-likelihood.
- **Pairs with step scheduling.** Benefits compound when combined with aggressive few-step samplers that native decoding cannot match.

## Sources

- Paper: *Joint Discrete Diffusion* — Bjerregaard, Winther (U. Copenhagen / DTU, 2026) — [arXiv:2612.29437](https://arxiv.org/abs/2612.29437).
