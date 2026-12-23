# R3 (router replay)
*Depth — record MoE routing at sample time and replay it at training time to cut trainer-sampler KL.*

**TL;DR:** In asynchronous RL on a large MoE model, trainer and sampler can route the same token to different experts because the weights are slightly stale — this drifts logits and corrupts the importance ratio. R3 records which experts the sampler picked for each token and the trainer replays those routing decisions. Cuts trainer-sampler mismatch KL by 60% at ~1% decode throughput overhead.

**Prereqs:** [_moe](../architectures/_moe.md), [partial-rollouts](partial-rollouts.md)
**Related:** [icepop](../post-training/icepop.md), [intellect-4 case study](../case-studies/intellect-4.md)

---

## What it is

An asynchronous-RL stability technique specific to MoE models. The sampler records per-token routing (which experts were chosen and their gates); the trainer, during backward, forces the same routing even though its weights have moved.

## How it works

### Capture (sampler side)

For each token, record the top-k expert indices and their router gates. INTELLECT-4 stores routes in the **KV cache** so retrieval is zero-cost during decode — total overhead ~1% of decode throughput.

### Replay (trainer side)

During the trainer's forward+backward for that rollout token:

1. Load the recorded routes.
2. Override the router top-k selection with the recorded indices.
3. (Optionally) override gates too, or renormalize.
4. Expert GEMMs use the recorded expert assignment.

Gradients flow through the experts that were *actually* used by the sampler, matching the sampled trajectory exactly.

### Composition

Pairs with [IcePop](../post-training/icepop.md) exact-score-centering and sampling-support capture: together they close trainer-sampler mismatch KL (<0.0070 over 1000+ steps in INTELLECT-4's run).

## Why it matters

- **Hidden MoE drift.** In dense models, trainer-sampler drift is a shift in logits. In MoE it is often a change in *which expert fires*, which is discontinuous — small weight changes can flip the top-1 expert and radically change the output.
- **60% KL reduction** is a large effect for a 1%-overhead trick.
- Together with sampling-support capture, enables stable multi-day asynchronous RL on a 284B/13B-active MoE — previously fragile at this scale.

## Gotchas & tricks

- **Route staleness.** If the sampler's weights were so stale that its route is a terrible choice for the current trainer, replay can be a *negative*; the >64-step staleness drop policy guards against this.
- **Gate replay vs route-only.** The paper stores routes in the KV cache; whether to also replay the exact gate values or renormalize under current weights is a design choice with quality tradeoffs.
- **Storage.** Storing route indices per token scales with context × top-k; the KV-cache piggyback makes this nearly free but the storage is real.
- **Non-MoE models don't need it.** R3 is specific to models where routing is a discrete choice; dense models get all the benefit from importance sampling + IcePop alone.

## Sources

- Paper: *INTELLECT-4* — Prime Intellect Team — 2026 — [arXiv:2612.35428](https://arxiv.org/abs/2612.35428)
