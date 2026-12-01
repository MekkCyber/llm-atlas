# Speculative decoding

*Taxonomy — accelerate autoregressive decoding by proposing cheap drafts and letting the main model verify them in parallel.*

**TL;DR:** Autoregressive decoding is memory-bandwidth-bound: each new token needs one forward pass through tens of billions of weights to produce one scalar. Speculative decoding breaks the one-token-per-pass ceiling by having a cheap **drafter** propose K tokens ahead and letting the **main model** verify them in a single parallel pass. Accepted tokens are kept; the first reject point starts a re-decode. Modern variants differ in *what* the drafter is: a smaller external model, an attached head, trained prediction heads, or a native multi-token-prediction head.

**Related taxonomies:** *(none yet)*
**Depth files covered here:** [dmtp](dmtp.md) · [mtp](../pre-training/mtp.md)

---

## The problem

For a single user and a large model, decoding is bottlenecked by HBM bandwidth, not FLOPs. Each new token reads the full weight set and emits one scalar logit — rising arithmetic intensity is the only route to speedup. Batching helps multi-user serving but not latency for a single request. Speculative decoding attacks single-user latency directly: verify K speculative tokens in one pass, accept them when they match, otherwise fall back.

## The shared pattern

Three ingredients: a **drafter** $q(y \mid x)$ that is cheaper than the main model $p(y \mid x)$; a **verifier step** that runs $p$ in parallel on the drafted $K$ positions; an **acceptance rule** that keeps a prefix of drafts and resamples on the first reject. All variants fit this shape — they differ in where the drafter comes from and how its distribution is calibrated to $p$.

## Variants

| Technique | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| Draft-model speculative | Small sibling LM drafts | Needs training/alignment to main | General-purpose, first-wave setups |
| [mtp](../pre-training/mtp.md) | Native multi-token head trained end-to-end | Must be built into pretraining | Base model already ships with MTP head |
| Medusa | Extra prediction heads on a frozen base | Post-hoc, no retraining | Can't retrain the base |
| EAGLE / EAGLE-2 | Draft from hidden states, not tokens | Adds attention-style drafter | Longer accept lengths than Medusa |
| Lookahead / prompt lookahead | Draft from the prompt n-grams | Zero extra params, data-dependent | Code/docs with high repetition |
| Block drafting (DFlash etc.) | Parallelize the drafter itself | More draft compute per step | Latency-critical serving |
| [dmtp](dmtp.md) | MTP head drafts first token, parallel drafter fills tail | Needs native MTP head | Models shipped with MTP (DeepSeek-V3-style) |

## How to choose

- **Model ships with MTP head** (DeepSeek-V3, Qwen3-style with MTP): start with native [mtp](../pre-training/mtp.md) self-speculative decoding; it's free once trained and already well-calibrated. Add [dmtp](dmtp.md) if you want block-level drafts.
- **Frozen base you can't retrain**: Medusa or EAGLE-2 — post-hoc, modest cost.
- **Latency is the bottleneck, throughput is not**: block drafting (DFlash, DMTP) raises accepted length per step at the cost of more draft compute.
- **Small + large model stack already deployed**: draft-model speculative is operationally simplest.

## Adjacent but distinct

- **Continuous batching** — multi-user throughput, not single-user latency; orthogonal to speculative decoding.
- **Parallel decoding / lookahead inference (Jacobi, lookahead)** — fixed-point iteration variants; use the main model as its own drafter without explicit speculation.
- **Beam search** — multi-hypothesis search, not acceleration.

## Sources

- Paper: *Fast Inference from Transformers via Speculative Decoding* — Leviathan et al., Google, 2023 — the canonical drafter-verifier formulation.
- Paper: *Medusa* — Cai et al., 2024 — post-hoc multi-head drafting.
- Paper: *EAGLE* / *EAGLE-2* — Li et al., 2024 — hidden-state drafting.
- Paper: *DeepSeek-V3 Technical Report* — DeepSeek, 2024 — productionized MTP self-speculation at 671B scale.
- Paper: *DMTP: A Better First Token for Block Drafting via MTP* — Qwen, 2026 — MTP-first + parallel-tail block drafting.
