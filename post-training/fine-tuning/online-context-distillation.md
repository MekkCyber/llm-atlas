# Online Context Distillation
*Depth — training a LoRA adapter during inference so a reference document can be dropped from the prompt.*

**TL;DR:** Keep the reference document in the prompt for the first few queries; while serving, mask the document tokens in attention and use the block-wise residuals as *ridge-regression targets* for a LoRA update. After ~50 requests the adapter has absorbed the document's effect on the residual stream and the document can be removed. On three Mistral-7B classification tasks the document-less model retains 81.6% accuracy vs. 81.9% in-context — a ~0.4 pp gap at a fraction of the serving cost.

**Prereqs:** [README.md](README.md), [../_post-training.md](../_post-training.md)
**Related:** [../../inference/README.md](../../inference/README.md)

---

## What it is

A middle option between **long-context prompting** (reliable but expensive — KV cache for an 8K-token document is ~1 GiB per request slot) and **offline fine-tuning** (cheap at serve time but requires separate infrastructure and a data pipeline). It lets a long document *bake itself into a small adapter* during normal production traffic, with no separate training job.

## How it works

Fused inference + training kernel. For each incoming query:

1. Run a forward pass with the document in context, producing block-wise residual activations.
2. On the *same* forward pass, run a parallel pass with the document tokens masked out of attention. Record the residuals this produces.
3. The targets are the difference — what the document *added* to the residual stream at each block.
4. Fit a LoRA via closed-form **ridge regression** on those block-wise targets, applied directly to the adapter's weight matrices.
5. Mix the newly-updated LoRA into the deployed model (atomic swap).

After enough requests have passed through this pipeline (~50 in the paper), the document can be dropped from the prompt entirely; the LoRA alone reproduces its effect.

## Why it matters

- **Document-less inference accuracy 81.6% vs. 81.9% in-context** on three classification tasks with Mistral-7B — ~0.4 pp gap.
- Training overhead above a vLLM inference pass: **~4% compute**.
- **26.6–46.9% cheaper** than a statically KV-cached document; **75.5–90% cheaper** under production-style cache-hit distributions.
- LoRA adapter: **~80 MiB VRAM** vs. ~**1 GiB KV cache** for an 8K-token document per request slot.
- No separate training infrastructure; no per-customer fine-tune job; no idle GPUs between training and serving.

For workloads with heavy document re-use but imperfect cache hit rates (customer-specific docs in a multi-tenant system), this is a strict Pareto improvement.

## Gotchas & tricks

- Only safe for *static* documents; if the document changes often, the adapter will lag reality.
- Ridge regression on residuals is linear — the adapter can mimic the document's *effect on representations*, not arbitrary reasoning. Works best on classification / retrieval / style, less well on rare facts that need exact token-level recall.
- Early queries pay the full in-context cost; the amortisation only kicks in once the adapter is converged.
- Hot-swapping the adapter is the production-y hard part — if swaps happen under load, in-flight requests must either pin the old adapter or accept a bounded discontinuity.
- Compose with KV-cache prefix caching rather than replace it — if your cache hit rate is already 100%, the win disappears.

## Sources

- Paper: *Online Context Distillation: Learning from a Single Forward Pass* — Derehag, 2026 — [arXiv:2612.26372](https://arxiv.org/abs/2612.26372)
