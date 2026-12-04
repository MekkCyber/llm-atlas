# Expert Streaming (Millie-2 style)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Serve a very large MoE on a device whose RAM is smaller than the model, by **predicting which experts a layer will need** and preferentially routing to experts already resident in RAM. Non-resident experts are fetched asynchronously during earlier layers' compute. Deployed in Millie 2 to run a 177B MoE on a 12 GB iPhone 18 Pro at 14.1 tok/s (short context) and 9.9 tok/s (1M context).

**Prereqs:** [../architectures/_moe.md](../architectures/_moe.md), [../architectures/aux-loss-free-balancing.md](../architectures/aux-loss-free-balancing.md)
**Related:** [dynamic-expert-sparsification.md](./dynamic-expert-sparsification.md) · [residency-biased-attention.md](./residency-biased-attention.md)

---

## What it is

A 177B-parameter MoE's weights plus attention data can total ~69 GB — far more than a phone's RAM. Loading an expert from storage per token is too slow: NVMe reads at hundreds of MB/s, phone storage at tens, so touching even one unloaded expert per layer crushes throughput.

Expert streaming solves this with two mechanisms:
- **Predict ahead** which experts the layer will likely need, so loads overlap compute from earlier layers.
- **Bias the router** to prefer experts already in RAM when the top-K choice is roughly tied, so prediction mistakes degrade quality gracefully rather than stalling.

It is the MoE-world analogue of OS-level page prefetching, with a learned router instead of hardware locality heuristics.

## How it works

Per MoE layer forward pass:

1. **Residency-aware routing**. The router computes top-K expert affinities. Before picking, a small bonus is added to experts currently resident in RAM; ties and near-ties break toward residency.
2. **Prediction**. A tiny predictor (often a linear head over the previous layer's hidden states) outputs a probability-of-use per expert for *this* layer. High-probability non-resident experts are enqueued for async storage read.
3. **Overlapped load**. Enqueued reads run during earlier layers' compute. By the time the MoE layer actually routes, its predicted experts are more likely to be resident.
4. **Fallback**. If the router picks a non-resident expert that was not predicted, a synchronous read stalls the pipeline — rare, by construction.

Training detail: the model's **shared scales for compressed weights** are fine-tuned under the *same* expert-selection constraints used on-device, so quality is measured end-to-end with the residency bias active.

## Why it matters

- **Unlocks on-device models 10×+ larger** than the device's RAM, by letting most of the model live in storage.
- **Combines with router training**: fine-tuning with residency-biased routing makes the trick near-lossless, not a hack layered on afterward.
- **Composes with [dynamic-expert-sparsification](./dynamic-expert-sparsification.md)** (pick which experts to keep hot) and [residency-biased-attention](./residency-biased-attention.md) (same idea for the KV cache).

## Gotchas & tricks

- **Residency bonus size** is a hyperparameter: too large, the router never picks a cold expert and quality degrades; too small, the stream effectively serves no one.
- **Predictor quality matters**: a bad predictor turns streaming into synchronous reads. Train it on in-the-wild traffic, not just benchmark data.
- **Storage bandwidth sets the ceiling**: on devices where storage bandwidth equals or exceeds RAM access of the expert footprint, streaming is pointless.
- **Fine-tune with the eviction schedule**: if the model is trained with a specific residency regime, deploying it with a different one (bigger / smaller RAM) can hurt. Train once at the smallest target device profile.
- **Shared experts** go permanently in RAM — always-active capacity cannot be streamed.

## Sources

- Paper: *Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context* — Ben Krause — 2026 — [arXiv:2611.41874](https://arxiv.org/abs/2611.41874).
- Related: PowerInfer (expert hot/cold routing for CPU-GPU), MoE-Infinity, LLM-in-a-Flash.
