# Unified Multimodal Models (UMMs)

*Taxonomy — single models that both **understand** and **generate** multiple modalities (typically text + images).*

**TL;DR:** A UMM collapses the historical "VLM for input, diffusion model for output" split into one network. The family splits on **where generation lives**: a *separate* generation branch sharing only the embedding, a *shared backbone* with a small pixel head, or a *role-routed MoE* where some experts specialize in generation. The modern tradeoff is between keeping full VLM understanding quality vs reaching dedicated-DiT generation quality.

**Related taxonomies:** [../architectures/_moe.md](../architectures/_moe.md)
**Depth files covered here:** [dimension-bottleneck](dimension-bottleneck.md) · [verified-visual-search](verified-visual-search.md) · [adaptive-cot-vlm](adaptive-cot-vlm.md) · [../architectures/asymmetric-mot](../architectures/asymmetric-mot.md)

---

## The problem

Classical multimodal pipelines use:
- A **VLM** (vision encoder + LLM) to read images and produce text.
- A **diffusion model / DiT** to produce images from text.

These are trained separately, interact only through prompt strings, and cannot *jointly reason* across modalities (no iterative edit-and-re-see, no text that conditions on a self-generated image). A UMM is a single network trained so one forward pass can do either direction and keep latent state across turns.

What goes wrong naively:
- **Generation eats understanding**: joint training pulls the representation toward pixel reconstruction, and the model's VQA accuracy collapses.
- **Low-dim projection bottleneck**: using a single hidden vector for both reasoning *and* pixel generation is too narrow.
- **Scheduler mismatch**: understanding is autoregressive discrete, generation is diffusion/continuous; combining them needs a shared representation.

## The shared pattern

```
    image / text ──▶ shared encoder (VLM backbone)
                             │
                             ▼
                      shared transformer stack
                             │
          ┌──────────────────┴──────────────────┐
          ▼                                     ▼
   text decoder                        pixel / latent head
   (autoregressive)                    (diffusion or AR pixels)
```

Every UMM has:
- **A shared backbone** doing most of the compute.
- **Two heads** (text + pixel), with different loss functions sharing gradients.
- A **training curriculum** balancing generation and understanding data mixes.
- Some mechanism to **prevent interference** between the two heads.

## Variants

| Technique | Key idea | Main tradeoff | When it wins |
| --- | --- | --- | --- |
| Dual-branch (Chameleon / Fuyu) | Separate pixel-token output head | Easy to train; weaker understanding at scale | Early-stage UMMs |
| Cascaded VLM + external diffusion | VLM conditions a frozen DiT via text/embeddings | Easy to compose; loses joint reasoning | When you must reuse a strong DiT |
| Shared backbone + pixel head (Beers) | VLM backbone + small pixel head; [dimension-bottleneck](dimension-bottleneck.md) keeps understanding intact | Generation quality capped by head width | Preserving understanding at UMM scale |
| Role-routed MoE ([asymmetric-mot](../architectures/asymmetric-mot.md)) | Separate experts for understanding vs generation in one MoE | Needs staged curriculum (PHT) | Large MoE UMMs (WeGen2) |
| Diffusion-based unified (Transfusion, BAGEL) | Shared transformer runs discrete-text + continuous-image noise jointly | Complex scheduling | When image quality parity is the priority |

## How to choose

- **Default modern pick**: shared-backbone with a dedicated generation sub-network (either a head with dimension bottleneck, or a role-routed MoE). Dual-branch is now mostly legacy.
- **If you want to reuse an existing DiT**: cascaded is fine. Accept that you lose multi-turn edit-and-see.
- **If you have MoE infra**: A-MoT lets you scale generation capacity without hurting understanding — but PHT is non-negotiable to prevent role collapse.
- **If understanding is the priority**: Beers-style dimension bottleneck + progressive training. The pixel head stays small and gated.

## Adjacent but distinct

- **Vision-language models (VLMs)** — generate text only, do not model pixels. UMMs are a superset.
- **DiT / latent diffusion** — generate pixels only, no language understanding. The "output side" of a UMM.
- **[_moe](../architectures/_moe.md)** — a scaling mechanism UMMs often adopt (A-MoT) but not a UMM-specific concept.

## Sources

- Team Chameleon — *Mixed-Modal Early-Fusion Foundation Models* (2024).
- *Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model* (2024).
- *BAGEL*, *Fuyu*, *Qwen-VL* technical reports.
- *Beers* — 2026 — [arXiv:2612.03216](https://arxiv.org/abs/2612.03216).
- *WeGen2* — 2026 — [arXiv:2612.01618](https://arxiv.org/abs/2612.01618).
