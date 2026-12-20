# Depth Pruning
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Depth pruning removes whole transformer blocks and then repairs the model with a short fine-tune. The hard part is choosing *which* blocks to remove: most criteria score pre-repair damage, but what matters is post-repair quality. This file covers the general method and a 2026 selection rule that scores each candidate block by how much its removal harms the model's **in-context learning** — a cheap forward-pass proxy for "can repair recover from this?"

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md), [../architectures/transformer-block.md](../architectures/transformer-block.md)
**Related:** [../post-training/fine-tuning/README.md](../post-training/fine-tuning/README.md)

---

## What it is

Depth pruning drops entire layers of a transformer (as opposed to width pruning, which drops heads/neurons). The appeal is operational simplicity: fewer layers → fewer forward passes → faster inference, with no change to the attention kernel. The cost is capability loss. The standard pipeline is:

1. Select a set of blocks to remove.
2. Fine-tune (full, SFT, or knowledge-distillation) on a repair dataset.
3. Evaluate.

Most of the literature focuses on step 1 with criteria like angular distance between adjacent block outputs, Shortened-LLaMA cosine, or loss-on-removal. These score *pre-repair* damage, which — crucially — does not predict post-repair quality.

## How it works

The ICL-rehearsal criterion (Dec 2026):

1. For each candidate removal set, measure the model's few-shot in-context-learning accuracy with and without that set removed, on a probe corpus.
2. The score for a candidate is the drop in ICL accuracy caused by its removal. No gradient, no fine-tune — pure forward passes.
3. Rank candidates by score; pick the smallest drop for a target compression ratio.

The motivation: in-context learning is an implicit weight-update mechanism. If removing a block destroys the model's ability to absorb demonstrations in-context, then fine-tune repair — which is also a weight-update mechanism — probably can't recover either. The proxy captures something fine-tuning's optimizer uses.

For VLMs, the paper extends the criterion separately to the vision tower and language tower: the removal budget split decides which downstream capabilities survive repair (OCR vs chart reasoning, for instance).

## Why it matters

- **Training-free selection.** Pre-repair damage criteria are cheap, but they are bad predictors. A gradient-based "simulated repair" is expensive. ICL-rehearsal is forward-pass-cheap and empirically predictive.
- **Best 5-model average at 25% removal** under both tested repair objectives, across 1.6K prune-and-repair runs on five LMs.
- **VLM extension.** Split-budget analysis gives a principled handle for VLM compression where current practice is ad-hoc.

## Gotchas & tricks

- **Probe-set sensitivity.** The ICL probe corpus matters; use demos covering the capabilities you intend to repair for.
- **Repair budget confounds.** Longer repair fine-tunes can close the gap between selection rules; the criterion's advantage is largest at short repair budgets.
- **Combine with width pruning cautiously.** Width pruning changes layer dimensions and invalidates many block-swap recipes; apply depth first, width second.
- **Don't remove layers 0 or $L{-}1$.** Edge blocks have outsized representational roles; most criteria including this one implicitly avoid them.

## Sources

- Paper: *In-Context Learning as a Rehearsal of Recovery for Depth Pruning* (2026) — [arXiv:2612.29360](https://arxiv.org/abs/2612.29360).
