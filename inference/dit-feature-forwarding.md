# Cross-Step Feature Forwarding (fwDiT)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A training-light addition to diffusion transformers (DiT) that **carries late-layer features from one sampling step to the next**, threading information through a channel richer than the low-dim sample. A trainable projector maps those features into the next step's input stream; a LoRA adapter on the frozen pretrained DiT learns to use them. Delivers ImageNet 256² unguided FID 1.74 on SiT-XL/2 (from 8.67) and 1.30 on REPA after ~2 epochs of fine-tuning.

**Prereqs:** [../architectures/transformer-block.md](../architectures/transformer-block.md)
**Related:** [../architectures/multi-head-attention.md](../architectures/multi-head-attention.md) · [../multimodal/_unified-multimodal-models.md](../multimodal/_unified-multimodal-models.md)

---

## What it is

Each DiT sampling step computes rich internal features (hidden states in every layer) and then discards all of them: the only thing passed to the next step is the *denoised sample*, a low-dimensional tensor. This bottleneck is why DiTs rely on classifier-free guidance (CFG) — the only way to push more information per step is to run the net twice (conditional + unconditional) and interpolate.

fwDiT inserts a direct **feature highway** between consecutive steps. The idea: late-layer features from step $t$ already encode guidance-like information; forward them to step $t-1$ and the model needs CFG less (or at all). The architecture addition is small enough to train with LoRA on top of a frozen pretrained DiT.

## How it works

Per sampling step $t \to t-1$:

```
# At step t (inference):
hidden_late_t  = backbone.layers[L].output         # last-k layer features
projected_t    = projector(hidden_late_t)          # trainable, cheap

# At step t-1 input:
x_{t-1}_input = concat(sample_{t-1}, projected_t)   # or additive residual
output_{t-1}  = backbone(x_{t-1}_input; lora_adapter)
```

Trained components:
- **Projector** — small MLP mapping the forwarded features into the next step's input shape.
- **LoRA adapter** on the frozen pretrained DiT — learns to consume the forwarded features without destroying the base model.

Inference knobs:
- **Adapter scaling** — scale the LoRA's influence per sampling step.
- **F-CFG (feature-space CFG)** — amplify the condition-specific part of the forwarded features (the analogue of CFG in feature space, cheaper than full CFG).

## Why it matters

Three concrete wins:
- **Cuts unguided FID dramatically** — SiT-XL/2: 8.67 → 1.74 (2 epochs); REPA: 6.00 → 1.30 (with F-CFG). The smaller SiT-L/2 beats SiT-XL/2 after one epoch.
- **Substitutes most of CFG's cost** — CFG doubles inference FLOPs per step; fwDiT adds a small projector + LoRA path, keeping inference at ~1× base cost while recovering CFG-like quality.
- **Training-light** — ~30 min on one GPU more than halves SiT-XL/2's unguided FID. Works with frozen backbones.

## Gotchas & tricks

- **Which layer to forward from** matters — late layers carry the most semantic / guidance-relevant signal; forwarding from early layers degrades.
- **Features must be projected, not concatenated raw** — the projector handles dimension mismatch and prevents scale blowup.
- **LoRA rank sweet spot**: 16–32 in the paper's working ranges; higher ranks erase the base model's structure.
- **F-CFG amplification is step-dependent** — too high late in sampling introduces artifacts. Decay the amplification over $t$.
- **Not a replacement for CFG everywhere** — on hard conditional generation tasks (compositional prompts), combining fwDiT + a small CFG scale beats either alone.

## Sources

- Paper: *fwDiT: Boosting Diffusion Transformers with Cross-Step Feature Forwarding* — 2026 — [arXiv:2612.02632](https://arxiv.org/abs/2612.02632).
- Related: SiT, REPA, DiT; classifier-free guidance (Ho & Salimans, 2022).
