# Faithful Token Attribution for VLMs
*Depth — attributing a VLM's output to specific image and text input tokens via modality-aware pairwise scores and closed-form aggregation over direct and indirect reasoning paths.*

**TL;DR:** **VTrace** (U. Queensland, 2027) is a post-hoc attribution method for vision-language models. It argues that existing methods (1) underweight visual evidence relative to text tokens and (2) trace only the first-order influence of image tokens, missing the indirect paths by which visual evidence shapes later text outputs. VTrace fixes both with **modality-aware pairwise attribution**, a **closed-form sum over all direct-and-indirect paths**, and **cross-modal calibration** that rebalances text vs. image contribution.

**Prereqs:** [README.md](./README.md), [multimodal/README.md](../multimodal/README.md)
**Related:** [architectures/multi-head-attention.md](../architectures/multi-head-attention.md)

---

## What it is

A faithfulness-first attribution framework for VLMs that answers: for this output token, how much did each input image patch and text token actually contribute? "Faithful" here means the attribution scores predict output change under input perturbation — not just look plausible.

## How it works

Three moves, composed:

1. **Pairwise modality-aware scores.** For each (input-token, output-token) pair, compute a score that respects the cross-modal distinction — image tokens and text tokens live on different scales, so naive gradient sums under-attribute whichever modality has smaller activations on average.
2. **Closed-form path aggregation.** Influence flows through attention along many paths: input image → intermediate text tokens → output. VTrace derives a closed form that sums over all such paths (direct and indirect) rather than only the first-order image→output path used by many baselines.
3. **Cross-modal calibration.** After scoring, renormalize modalities so a strong text prior doesn't suppress genuine image contribution. The calibration is learned on a small held-out set.

## Why it matters

Faithful attribution is the missing foundation for debugging VLM failures. Without it, "the model hallucinated" or "the model ignored the image" is essentially uninspectable. VTrace gives a usable tool for that triage, and beats seven prior baselines on six visual-reasoning benchmarks — with the largest gains exactly where the answer actually requires looking at the image.

## Gotchas & tricks

- Calibration weights are dataset-specific; transfer requires either re-fitting or broad calibration sets.
- Path-sum aggregation is cheap in forward attention but needs care for multi-hop attention patterns in deep VLMs.
- Faithfulness metrics themselves are contested — the paper uses perturbation-based proxies; pair with downstream-debug usefulness where possible.
- Does not yet cover audio/video modalities; same framework should extend, but the scale-balancing becomes more fraught.

## Sources

- Tracing the Evidence: Faithful Token Attribution Through Vision-Language Reasoning — Yuan, Wang, Qiu, Wang, Huang (U. Queensland), 2027 — [arXiv:2609.37656](https://arxiv.org/abs/2609.37656)
