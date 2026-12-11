# Omnimodal Embeddings (WeMM-Embedding-Omni)
*Depth — a single embedding space across text, image, visual doc, audio, and audio-visual video.*

**TL;DR:** WeMM-Embedding-Omni is a family of embedding models (0.9B to 35B-A3B MoE) that map text, images, visual documents, audio, and audio-visual video into **one shared vector space**. Instead of training a separate retriever per modality and aligning afterward, the model trains one backbone jointly across all five. Reports SOTA on MMEB-v3, MAEB, MVEB, MIEB-lite, and MTEB retrieval; weights and code open.

**Prereqs:** [_moe](../architectures/_moe.md)
**Related:** [causal-vit](./causal-vit.md)

---

## What it is

A retrieval-time **omnimodal encoder**: a single model whose output is a dense vector such that nearest-neighbor search across modalities is meaningful. Replaces the "one retriever per modality, align via contrastive loss" multi-stage pipeline with a shared backbone trained jointly on all modalities at once.

## How it works

- **Sparse-MoE backbone** at scale — the largest configuration is 35B total, 3B active ("35B-A3B"). Shared experts across modalities with routing adapting to modality signals.
- **Joint training** across text ↔ text, image ↔ text, doc ↔ text, audio ↔ text, and audio-visual video ↔ text pairs. All losses share the same output head.
- **0.9B → 35B-A3B scaling** keeps the same recipe, letting deployers trade quality for serving cost.
- **Modality-specific tokenization** feeds a shared transformer; the MoE routing is what lets the model specialize per modality without duplicating the dense parameters.

## Why it matters

- Unifies the frontend for **multimodal RAG**: one vector store, one nearest-neighbor call, no cross-modal re-ranking step.
- Cheap at serving time — MoE activation keeps per-query FLOPs at the 3B scale even for the 35B model.
- Reported SOTA across five benchmarks simultaneously, including video embedding where prior "text+image jointly trained" models tended to regress.

## Gotchas & tricks

- Audio-visual video is the hardest modality to balance in the mix; under-weighting it hurts video benchmarks while over-weighting it degrades text retrieval.
- Shared-space retrieval across very different modalities can yield spurious near-neighbors — e.g. an image and a sound both tagged "night" pull close. The paper's training mix is tuned against this but it is a real-world failure mode.
- 35B-A3B needs a serving stack with MoE routing; dense-only infra loses the efficiency story.

## Sources

- Paper: *WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales* — Zhou et al. (Tencent/WeChat Vision), 2026 — [arXiv:2612.15097](https://arxiv.org/abs/2612.15097)
