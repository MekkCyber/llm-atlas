# Dynamic Expert Sparsification (KEEP)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Pick the experts to keep for MoE decoding **per request**, not offline. Run prefill on the dense model; feed the observed routing statistics into a small linear predictor (calibrated once); use its prediction to select the top-K experts for decoding; stream the remaining experts across GPU, host RAM, and disk so decoding never reads from disk. Keeps ≥99% of dense accuracy at 50% sparsity and 90–97% at 75% across MoEs from 35B to 749B parameters, with up to 3× decoding throughput over FreeToken and llama.cpp.

**Prereqs:** [../architectures/_moe.md](../architectures/_moe.md), [../architectures/capacity-factor.md](../architectures/capacity-factor.md)
**Related:** [../architectures/aux-loss-free-balancing.md](../architectures/aux-loss-free-balancing.md) · [expert-streaming.md](./expert-streaming.md) · [residency-biased-attention.md](./residency-biased-attention.md)

---

## What it is

Static MoE pruning picks a fixed subset of experts to keep at inference. It collapses past ~50% sparsity because expert importance **shifts across prompts, across domains, and between the prefill and decoding stages** — fixing the subset wastes capacity on the wrong experts for most inputs.

KEEP makes the selection **dynamic and per-request**. During prefill it watches which experts the dense model routes to; a lightweight predictor extrapolates which of those will matter for the decoding stage; decoding runs on the predicted subset. The whole flow adds a tiny overhead to prefill and saves orders of magnitude on decoding memory.

## How it works

Per request:

1. **Prefill on the full model**. Record routing statistics per layer: top-K expert indices, their gate weights, and their usage counts.
2. **Predict the decoding expert set**. A **single-layer linear predictor** per MoE layer takes the prefill routing stats and outputs a score per expert; take top-K to form the "keep set". The predictor is calibrated offline on a small held-out set of prompts; no retraining of the MoE itself.
3. **Tiered memory layout**. Retained experts go to GPU; next-tier experts go to host RAM; cold experts go to disk. During decoding, only the GPU/host tier is touched, so decoding never hits disk.
4. **Decode on the keep set**. Standard MoE decoding, but the router's choices are clamped to the kept experts.

## Why it matters

- **Serves much larger MoEs on much smaller hardware**: enables GPU-resident or GPU-plus-host decoding on 749B MoEs that previously required disk reads per token.
- **No retraining**: predictor is a linear head calibrated post-hoc. Deploy in a day.
- **Up to 3× decoding throughput** vs specialized MoE engines (FreeToken, llama.cpp) on comparable configs.
- **Preserves accuracy**: ≥99% of dense accuracy at 50% sparsity; 90–97% at 75% — the regime where static pruning collapses.

## Gotchas & tricks

- **Prefill overhead is small but real**: adds one routing-stat accumulation per layer. Negligible for long-prefill workloads; noticeable for very short prompts.
- **Predictor calibration set**: ~1k diverse prompts is enough. Calibrate per task family for best results.
- **Shared experts stay resident always**: the predictor only prunes routed experts; shared experts (DeepSeekMoE-style) are always on.
- **Stage mismatch**: do not reuse one predictor for both stages — prefill-stage and decoding-stage expert distributions differ. KEEP predicts decoding from prefill, not the reverse.
- **Composes with [expert-streaming](./expert-streaming.md)**: KEEP picks *which* experts to keep; expert-streaming decides *when* to load the ones not in GPU memory.

## Sources

- Paper: *KEEP: Dynamic Expert Sparsification for Mixture-of-Experts Models* — Maximilian Kleinegger, Dan Alistarh — 2026 — [arXiv:2611.36547](https://arxiv.org/abs/2611.36547).
- Related: FreeToken / llama.cpp MoE engines; MoE-Infinity, DeepSpeed-MoE-Inference.
