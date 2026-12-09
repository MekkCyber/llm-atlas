# Chain-of-Multimodal-Thought (CoMT)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Multimodal reasoning method that **interleaves text with continuous visual latents**: the model opens with a visual summary, then generates object-level visual latent "thoughts" as it refers to objects in its text CoT. Trained in two stages — supervised warm-up distilling from three frozen vision experts (DINOv2, Depth Anything V2, SAM 3), then RL refinement with on-policy distillation from a text-only teacher guiding the text side. Reported +4.8 points average over CoVT-4B across 16 multimodal benchmarks.

**Prereqs:** [attention.md](../fundamentals/attention.md), [long-cot-rl.md](../post-training/reasoning/long-cot-rl.md)
**Related:** [on-policy-distillation.md](../post-training/on-policy-distillation.md), [stepjepa.md](../post-training/reasoning/stepjepa.md)

---

## What it is

Visible chain-of-thought for VLMs typically reasons by re-describing images in text, which loses perceptual detail (positions, depths, fine-grained attributes). CoMT lets the model "point at" and re-encode visual regions **in continuous latent space** during reasoning — a visual-thinking-token that lives in the same stream as the textual CoT tokens.

## How it works

Two stages.

**Stage 1 — Supervised warm-up (vision-expert distillation).** The model's visual-thought tokens are supervised to carry information from three frozen vision foundation models:

- DINOv2 (semantic / object-level features)
- Depth Anything V2 (geometry)
- SAM 3 (segmentation-grounded object identity)

A projection loss aligns each visual-thought token with the ensemble of expert features at the referred object region. This gives the visual thoughts non-trivial content without end-to-end training against the LM loss alone.

**Stage 2 — RL refinement.** On-policy RL on reasoning tasks, with **two** reward channels:

1. Task reward (correct answer).
2. **Textual-reasoning distillation** from a text-only teacher: the student's text-channel distribution is pulled toward a strong textual-CoT teacher via on-policy distillation. Keeps the analytical structure of textual CoT while the visual-thought tokens carry the perceptual signal.

Inference interleaves: text tokens → visual thoughts for object references → text tokens → final answer.

## Why it matters

- Clean recipe for **visual thinking tokens** that aren't just another image-token pass. Teaches the VLM to re-see regions during reasoning rather than re-captioning them once up front.
- Combines distillation from multiple frozen vision experts with RL in a principled way: each expert gets its own target in Stage 1, then RL decides how to use them.
- +4.8 avg across 16 benchmarks over CoVT-4B is a strong signal that interleaved latent-visual reasoning beats pure textual CoT on perception-heavy tasks.

## Gotchas & tricks

- **Expert choice is load-bearing.** Swapping DINOv2 / Depth Anything V2 / SAM 3 for weaker encoders degrades Stage 1 supervision badly; the three cover semantics / geometry / identity respectively and don't trivially substitute.
- **Where to insert visual thoughts?** The paper trains the model to decide, but a rigid every-$k$-tokens schedule underperforms and a learned-insertion head is part of the Stage 2 RL reward.
- **Not interpretable in token form.** Visual-thought tokens are continuous — you can only read them via the vision experts they were trained to align with. CoT monitoring techniques designed for textual CoT don't directly apply.
- **Textual-CoT regression risk.** Without the Stage 2 on-policy distillation from a text-only teacher, the model's text channel degrades; the visual-thought tokens take over too aggressively.

## Sources

- Paper: *Chain-of-Multimodal-Thought: Interleaved Textual and Latent Visual Reasoning* — Bomin Wei et al., UC Berkeley, 2026 — [arXiv:2612.04778](https://arxiv.org/abs/2612.04778).
- Vision experts: DINOv2, Depth Anything V2, SAM 3 (standalone references in the vision-foundation-model literature).
