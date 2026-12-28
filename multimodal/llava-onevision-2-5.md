# LLaVA-OneVision-2.5
*Depth — a VLM designed around compressed video tokens rather than decoded pixel frames, for full-frame-rate streaming perception.*

**TL;DR:** Most VLMs consume decoded RGB frames at low effective frame rate — decode → vision encoder → projection → LLM, run per frame. LLaVA-OneVision-2.5 pushes the input boundary closer to the codec: it ingests compressed video tokens derived from the codec layer and avoids the per-frame decode + re-encode overhead that caps VLM frame rate. The result is a VLM that can sustain full frame rates for computer-use agents and embodied AI.

**Prereqs:** [README](README.md)
**Related:** [../agents/README.md](../agents/README.md), [../inference/README.md](../inference/README.md)

---

## What it is

A video-first VLM in the LLaVA lineage whose central design decision is where in the video pipeline the model's input lives. Most prior VLMs (LLaVA-1.5, LLaVA-OneVision-1, LLaVA-OneVision-2) consume decoded RGB frames — the pipeline is:

```
codec stream → decode (H.264/AV1) → RGB frames → vision encoder → projection → LLM
```

Each stage runs per frame. Decode + vision encoder are the slow steps; at 30 FPS they saturate even strong accelerators.

LLaVA-OneVision-2.5's pipeline instead reads *compressed* representations closer to the codec boundary:

```
codec stream → compact-token extract → projection → LLM
```

Decode is amortized or skipped where the codec's motion/residual structure can be read as model-ready tokens.

## How it works

### Codec-native input tokens

Modern video codecs (H.264, HEVC, AV1) encode a frame as a combination of (i) reference frames, (ii) motion vectors against those references, and (iii) residuals. The paper's input pipeline exposes these primitives — or a learned extractor over them — directly to a small token encoder, bypassing full RGB decode where possible.

For keyframes (I-frames), decoding to RGB is still needed; LLaVA-OneVision-2.5 keeps a path for it. For predicted frames (P/B), the codec-native path dominates runtime.

### Projection and LLM

After token extraction, a lightweight projection maps codec tokens to the LLM's embedding space. The LLM is a standard dense Transformer; no changes to the language side.

### Streaming inference

Because codec tokens are available frame-by-frame as the stream arrives, the model can start emitting output tokens with only a small frame buffer — the streaming regime computer-use agents need. The paper reports full-frame-rate operation compatible with 30+ FPS computer-use and embodied agent loops.

## Why it matters

- **Breaks the decode bottleneck for VLM perception.** Decode + vision-encoder throughput was the hard cap on VLM frame rate. Codec-native input is a plausible path around it.
- **Enables new deployment regimes.** Computer-use agents and embodied systems need VLM latency to track their control loop. This moves the achievable frame rate into that range on commodity hardware.
- **Suggests the next VLM design axis is the *pipeline*, not just the model.** Pure parameter count and vision-encoder quality don't help if the decoder is the bottleneck.

## Gotchas & tricks

- **Codec-specific.** The input path is tied to a codec (or a small set). H.264 vs AV1 vs proprietary formats need either a shared abstraction or codec-specific heads.
- **I-frame heavy content still pays decode cost.** Content with frequent scene cuts (many I-frames) reduces the savings. For continuous streams (screen capture, embodied camera) the P/B-frame dominance is high and the savings are near-maximal.
- **Compatibility with existing VLM benchmarks.** Many benchmarks ship pre-decoded JPEG frames. Evaluating a codec-native model on them requires either re-encoding to video or running the fallback decode path. The paper reports both.
- **No pixel-space fallback for visual-only tasks.** Tasks that need per-pixel detail (fine OCR, small-object detection) may suffer from the compressed representation's low-frequency bias. The model keeps a pixel path for those but at the usual throughput cost.
- **Streaming inference on the LLM side is a separate problem.** Codec-native input gives you frames fast; emitting tokens fast is the inference stack's job (KV cache management, speculative decoding, batching). This paper focuses on input.

## Sources

- Paper: *LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence* — Xie, Yan, Liu, Tang, et al., Glint Lab / MVP Lab, 2026 — [arXiv 2612.38897](https://arxiv.org/abs/2612.38897).
- Lineage: *LLaVA-OneVision* — Li et al., 2024 — direct predecessor.
- Related: *Video-LLaVA*, *VideoChat* — competing video-VLM designs with full-decode pipelines.
