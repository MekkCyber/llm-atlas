# Knowledge-Tree-Driven Data Curation

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A data curation pattern for domain-specialist LLMs in which an explicit **tree of domain concepts/tasks** is used to route scraped, generated, and synthetic data to the right coverage gap. Instead of filtering "high-quality" data uniformly, the tree says *what coverage is missing*, and a data flywheel preferentially fills those branches. Used in both LingSante-3.1-flash (medical) and SiliconCoder (semiconductor EDA) in late 2026.

**Prereqs:** [_data-curation](_data-curation.md), [quality-filtering](quality-filtering.md)
**Related:** [decontamination](decontamination.md), [deduplication](deduplication.md)

---

## What it is

Domain specialists lose to generalists in specific sub-areas not because the domain is hard, but because the training mix underweights those sub-areas. A "clinical reasoning" corpus might be rich in diagnosis but thin on drug-drug interactions; a Verilog corpus rich in RTL but thin on assertion-based testbenches.

Knowledge-tree-driven curation fixes this by making coverage *explicit*:

1. Build a hierarchical tree of concepts / tasks for the target domain, either hand-authored or extracted from textbooks / standards documents.
2. Classify every candidate training document against the tree.
3. Target a desired distribution over tree branches (uniform, log-uniform, or shaped to match downstream task distribution).
4. Route scraped and generated data to under-covered branches; filter from over-covered ones.
5. Iterate — as the model trains, evaluate per-branch competence and re-weight.

## How it works

Classification step matters most. Standard pipelines:

- Use a strong LLM (or a smaller distilled classifier) to tag each document with its deepest matching tree node. Multi-label when documents cover multiple topics.
- Store the tag so downstream filtering is cheap.

Shaping the mixture:

- Per-branch under-coverage drives **synthetic data generation** targeted at that branch (textbook-style explanations, QA pairs, worked problems).
- Per-branch over-coverage drives **downsampling** rather than filtering, so quality signal is preserved.

The "flywheel" aspect: after a training pass, the model is evaluated per-branch, and branches where the model is weak get more weight in the next round. This turns curation from a one-shot filter into an iterative process steered by the model itself.

## Why it matters

- Explicit coverage replaces implicit "more data is better." You can argue about *what is missing* rather than *what is high quality*.
- Lets domain specialists catch up to generalists where coverage, not scale, is the bottleneck. LingSante and SiliconCoder both out-perform larger generalist models on their domain benchmarks using this recipe.
- Transferable across domains — the pattern is the same for medical, legal, hardware, bio. Only the tree changes.

## Gotchas & tricks

- The tree is a model of the domain; a bad tree produces bad curation. Hand-authored trees reflect the authors' biases; extracted trees miss emerging subtopics.
- Classification errors compound at the leaves: deep nodes with few training docs get noisy tag distributions. Capping tree depth helps.
- Synthetic data for under-covered branches must be quality-filtered or it drowns out the real data. Rejection-sampling via a reasoning model is standard.
- Decontamination still applies — a branch that contains eval-adjacent content can leak eval signal into training. Standard [decontamination](decontamination.md) runs on top of the tree-shaped mix.
- Not a substitute for scale; it is a **mix-shape** technique. Total training data still has to be large.

## Sources

- Paper: *LingSante-3.1-flash: Pushing the Frontier of Medical Intelligence* — Ant Group — arXiv:2612.16318. Knowledge-tree-driven curation for medical.
- Paper: *SiliconCoder: Learning to Code Professionally across the Semiconductor Design Flow* — Tsinghua U., Zhiman AI, et al. — arXiv:2612.09384. Knowledge-tree-driven data flywheel for EDA / chip design.
