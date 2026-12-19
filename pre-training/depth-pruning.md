# Depth Pruning
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Remove entire transformer blocks (not individual weights or heads) from a trained LM, then repair the remaining stack. Classical scoring picks blocks whose removal causes the smallest **immediate** damage, but immediate damage is a poor proxy for **post-repair** quality — a layer can look expendable until you try to recover it. Scoring by **in-context-learning survival** is a cheap, training-free criterion that predicts post-repair quality better. Analysis: Anonymous (2026).

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md), [../architectures/transformer-block.md](../architectures/transformer-block.md)
**Related:** [../quantization/README.md](../quantization/README.md), [../architectures/_moe.md](../architectures/_moe.md)

---

## What it is

Three ways to shrink a trained LM:

- **Weight pruning / sparsity.** Set individual weights to zero.
- **Width pruning.** Remove whole attention heads, FFN dims, or neurons.
- **Depth pruning.** Remove entire transformer *blocks* — the cleanest cut: fewer blocks, same kernels, no sparsity format needed.

Depth pruning is the simplest to deploy (standard dense kernels, standard inference engines), but the question "which blocks are expendable?" has been noisy.

## How it works

### Pick blocks to remove

Given a trained model, choose a subset $B \subseteq \{1, \ldots, L\}$ of blocks to drop. Most methods score each candidate block $\ell$ by **immediate damage**:

$$
d(\ell) = \mathcal{L}(\text{model with block } \ell \text{ removed}) - \mathcal{L}(\text{full model})
$$

and remove the lowest-$d$ blocks. The problem: $d(\ell)$ measures *pre-repair* damage. Post-repair quality depends on whether whatever's left is a good *starting point* for repair.

### ICL-rehearsal scoring

Measure each candidate removal's impact on **in-context learning**. Treat ICL as an implicit weight update: give the pruned candidate a few-shot prompt and compare its ICL behavior to the full model's. A block whose removal breaks ICL cannot be compensated for by weight repair — ICL is a sensitive proxy for structural capacity.

The probe is forward-pass only: no training, no gradients, cheap.

### Repair

After removing $B$, repair the remaining stack with any of:
- Short SFT on a broad corpus.
- Distillation from the unpruned model.
- Lightweight LoRA fine-tune on target tasks.

### Results

Across >1,600 prune-and-repair runs on five LMs: the ICL-rehearsal criterion predicts post-repair quality better than immediate-damage baselines, especially when demonstrations are included in the probe. At 25% depth removal, it has the best 5-model average under both repair objectives tested. Extension to VLMs: splitting the pruning budget between vision and language components determines which modality survives repair.

## Why it matters

Depth pruning is the cleanest compression move — no sparsity format, no new ops, no custom kernels. The bottleneck has been noisy block-selection. A cheap, training-free probe that matches post-repair quality better than existing scores is a drop-in improvement for any depth-pruning pipeline.

The result also reframes ICL theoretically: as an implicit weight update whose structure depends on which layers survive. "Can this model still do few-shot learning on a toy task?" turns out to be a useful signal about the model's internal plasticity.

## Gotchas & tricks

- **Repair quality dominates.** No block-scoring method matters without a well-tuned repair phase; budget the compute proportionally.
- **VLM pruning splits are a trap.** The pruning budget silently reallocates between modalities; set per-component budgets explicitly.
- **Not interchangeable with width pruning.** Depth pruning changes the compute-per-token linearly; width pruning changes it quadratically in the pruned dim. Mix them only with care.
- **Contiguous-block removal is easier to deploy but usually worse** than scattered-block removal.
- **ICL probe design.** The quality of the demonstrations in the probe matters. The paper uses standard few-shot formats; task-tuned probes may help further.

## Sources

- Paper: *In-Context Learning as a Rehearsal of Recovery for Depth Pruning* — anonymous, 2026 — [arXiv:2612.29360](https://arxiv.org/abs/2612.29360).
