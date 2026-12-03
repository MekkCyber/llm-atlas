# Multimodal Embedding Models
*Depth — contrastive + distillation training recipes for VLM-backbone retrievers that embed text, image, and interleaved documents into one space, as in OpenEmbed.*

**TL;DR:** A multimodal embedding model takes (text, image, interleaved) inputs and emits a single dense vector per input, usable for retrieval across modalities. Modern recipes start from a VLM backbone (e.g. Qwen3.5-4B or 9B), train in two stages: (1) broad contrastive pretraining over dozens of heterogeneous datasets, and (2) targeted distillation from a stronger teacher to sharpen top-end retrieval. Open families (OpenEmbed) match leading closed-source multimodal embeddings on MMEB-V2 while releasing data, code, and weights.

**Prereqs:** [README.md](./README.md), [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../data/_data-curation.md](../data/_data-curation.md) · [../evaluation/README.md](../evaluation/README.md)

---

## What it is

Dense retrievers that work across image and text. Given a query (any modality or interleaved) and a corpus of documents (any modality), rank documents by cosine similarity of their embeddings. Typical uses:

- Image-text retrieval (caption ↔ image).
- Agent-memory lookup over screenshots and notes.
- Multimodal RAG (retrieve images relevant to a question).
- Tool selection over multimodal tool cards.

A VLM-backbone retriever reuses the backbone's shared representation, which is already multimodal — contrastive training on top sharpens it into a retrieval-shaped space.

## How it works

The modern two-stage recipe:

### Stage 1 — Broad contrastive pretraining
- Backbone: a pre-trained VLM (shared image+text encoder/decoder).
- Loss: symmetric InfoNCE across a *large* mixture of (query, positive) pairs — captions, image-text pages, QA, OCR, multimodal instruction data. OpenEmbed reports 122 datasets.
- Negatives: in-batch negatives are the default; hard negatives mined from the current model help later in Stage 1.
- Output head: pool the backbone's final-layer token representations to a single vector. Mean-pool or `[CLS]`-style; both work.

### Stage 2 — Distillation from a stronger teacher
- Teacher: a larger or higher-quality embedding model (open or closed).
- Loss: KL on softmax over a candidate list, or regression on teacher cosine similarities — "match the teacher's ranking."
- Smaller student can inherit most of the teacher's top-end retrieval quality at a fraction of the cost.

### Size family
A single recipe scales across sizes: OpenEmbed releases 0.8B → 9B. The recipe is unchanged across sizes; only backbone and batch size move.

## Why it matters

- **Backbone for VLM agents.** Long-horizon multimodal agents rely on a retriever at every step (memory, tool selection, reference lookup). Having an open, frontier-quality one removes a closed-API dependency.
- **Multimodal RAG infrastructure.** For interleaved documents (web pages, PDFs with figures), a single multimodal embedder is simpler and more accurate than cascading text + image models.
- **Transparent recipe.** Open data + code + weights means the recipe can be audited, decontaminated per application, and specialized to new domains.

## Gotchas & tricks

- **Dataset-mixture design is the whole game.** 100+ datasets look like a lot, but a few over-sampled ones dominate the learned similarity space. Mixture weights are more important than dataset count.
- **In-batch negatives collapse in small batches.** Multimodal retrieval likes very large contrastive batches; if your training infra tops out at 2k, mine hard negatives aggressively or the model under-ranks subtle distinctions.
- **Distillation can propagate teacher biases.** If the teacher over-ranks a style, the student does too. Keep an eye on held-out qualitative probes.
- **MMEB-V2 is one benchmark.** It doesn't cover every retrieval shape (long documents, interleaved pages, OCR-heavy content). Add domain-specific evals.
- **Pool choice matters for small models.** For sub-2B retrievers, a trained linear projection head on the pooled vector often beats mean-pooling by a visible margin.
- **Decontamination is harder than for pure-text retrievers.** Image–caption pairs can cross-contaminate with eval sets via near-duplicate images.

## Sources

- Paper: *OpenEmbed: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights* — Zhang, Yao, Zheng, Zhou, Xie — UCSC / UNC / Berkeley, 2026, arXiv 2612.02432.
- Related: MMEB-V2 benchmark; general contrastive-retrieval literature.
