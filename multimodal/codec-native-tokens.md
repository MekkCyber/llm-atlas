# Codec-Native Visual Tokens

*Depth — tokenize the compressed video codec's own representations instead of re-encoding frames with CLIP/SigLIP.*

**TL;DR:** Standard VLMs sample frames and encode each one with a vision encoder (CLIP, SigLIP) into dozens of visual tokens per frame — a token budget that cannot keep up with high frame rates. **Codec-native tokenization** runs one level higher: it reads the **codec's internal representations** (motion vectors, residual blocks, intra-frame tokens) and emits a much smaller sequence that is already motion-compensated and spatially sparse. Introduced at scale by **LLaVA-OneVision-2.5**, which outperforms Qwen3.5-9B on 22/23 offline video benchmarks with **2.3–24.1× fewer visual tokens** and streams at up to **30 fps**.

**Prereqs:** [multimodal/README](README.md)
**Related:** [inference/README](../inference/README.md)

---

## What it is

A design choice about where the visual tokenizer lives in the stack. Three options:

| Where the tokenizer lives | Example | Token budget |
| --- | --- | --- |
| On raw pixels (frame encoder) | CLIP, SigLIP ViT | Dozens per frame |
| On compressed frames (patch-level in a codec) | Some video Q-formers | ~10–20 per frame |
| **On codec-native representations** | LLaVA-OneVision-2.5 | 1–10 per frame equivalent |

Codec-native means: take the structured output of H.264 / H.265 / AV1 / similar codecs — intra-frame blocks, inter-frame motion vectors, residuals — and map *those* directly into the LLM's token space. The codec's job is already to remove redundancy; the VLM reuses that work.

---

## How it works

### The redundancy premise

A codec compresses a video by (a) describing each frame as a small residual over the previous frame plus motion vectors, and (b) describing intra-frame structure as a few quantized DCT blocks. Standard VLMs then *decode back to pixels* and re-encode with CLIP/SigLIP, paying for the structure the codec already recovered.

Codec-native tokenization skips the pixel round-trip.

### LLaVA-OneVision-2.5 at a glance

- **Model family:** 4B and 9B.
- **Input:** streaming video, up to **30 fps**.
- **Visual tokens:** generated from codec-native representations, not from per-frame vision encodings.
- **Output:** text — standard VLM interface.

### Headline numbers

- OV2.5-9B outperforms **Qwen3.5-9B on 22 of 23 offline video benchmarks**.
- Matches or exceeds Qwen3.5's best score on **10 benchmarks** with **2.3–24.1× fewer visual tokens**.
- Streaming perception at **30 fps**, which per-frame CLIP-style encoders cannot sustain at this quality.

## Why it matters

- **Visual-token budget is the dominant inference cost in modern VLMs.** A 10–24× token reduction at equal or better quality changes VLM economics the way MLA changed long-context LLM economics.
- **Enables real-time perception for agent and embodied systems.** 30 fps is the threshold for direct use in control loops and interactive agents.
- **Reuses engineering the field already owns.** Codecs have been optimized for 30 years; using their representations is low-risk.

## Gotchas & tricks

- **Codec coupling.** The tokenizer is fit to a specific codec family (H.264/H.265/AV1). A stream in a different codec needs a different adapter or a pre-transcode.
- **Loss of pixel-level detail.** Codec representations are optimized for perceptual quality, not for all ML tasks. Fine-grained text OCR or very small-object recognition may suffer; benchmarks that demand pixel-precise vision are not where codec-native shines.
- **Live streams vs offline files.** Codec-native tokens assume a decoder with access to the bitstream. Pre-decoded raw frames (e.g., a dataset of PNGs) don't carry motion vectors; you have to re-encode or fall back.
- **Benchmark coverage.** The reported 22/23 offline-video wins are at the OV2.5-vs-Qwen3.5 scale and benchmark mix; robustness on out-of-distribution video (surveillance, medical, aerial) is not yet characterized.
- **Streaming perception ≠ streaming reasoning.** 30 fps perception does not imply the LLM half of the model can keep up; the system still has to produce text at some rate.

## Sources

- Paper: *LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence* — Xie, Yan, Liu, Tang, Li, Yang, et al., Glint Lab / MVP Lab, 2026, [arXiv 2612.38897](https://arxiv.org/abs/2612.38897).
