# TileStream — Codec-Guided Video Tokenization
*Depth — use the video codec's per-region bit budget as a free signal for how finely a VLM should tile each frame.*

**TL;DR:** Video VLMs waste tokens on flat background and starve detail regions when tiling is uniform. TileStream reads **per-region bit cost from the video codec** (regions the codec spends bits on are the hard regions) and uses that to drive dynamic tiling: predictable areas merge into coarse tiles, motion / detail regions keep fine resolution, and the whole frame is covered. Interleaves tiles, audio, and text in one-second windows for streaming inference. Trains in **one stage** off Qwen3.5-9B and achieves **2.5–3.5× fewer visual tokens** than dense tiling with lower time-to-first-token on 256-frame prefixes.

**Prereqs:** [multimodal README](README.md)
**Related:** [inference README](../inference/README.md), [fundamentals/attention](../fundamentals/attention.md)

---

## What it is

A video-language model whose innovation is on the **tokenization side**, not the architecture side. Instead of learning an importance predictor or using a uniform grid, TileStream repurposes the signal that any modern video codec already produces: bits-per-macroblock, which is a direct proxy for perceptual difficulty and motion.

The model handles both offline video QA and live audio-visual interaction with the same tiling scheme, so the streaming path and the batch path share one representation.

## How it works

For each incoming frame:

1. **Read codec cost.** From the H.264/H.265/AV1 stream, extract per-macroblock bit allocation (available without full decode).
2. **Merge low-cost regions.** Adjacent macroblocks with low bit cost merge into coarse tiles. High-cost regions stay fine.
3. **Tokenize.** Each resulting tile is embedded at its chosen resolution via the vision encoder.
4. **Interleave with audio + text** in one-second temporal windows.
5. **Decode.** The LLM processes the interleaved stream; streaming output starts as soon as the first window is encoded.

Trained end-to-end in a single stage from Qwen3.5-9B as the backbone — no separate importance-predictor pretrain, no two-stage tile-selector + VLM pipeline.

## Why it matters

- **Free supervision.** Codec cost is a *compute-for-free* signal that aligns with "what part of the frame matters." No additional model to train, no labels to collect.
- **Streaming-native.** The one-second interleave makes TileStream a live interaction system, not just an offline VQA model — same representation serves both.
- **Token budget actually drops.** 2.5–3.5× fewer tokens is a real serving win at long prefix length; lower TTFT at 256 frames matters for interactive use.

## Gotchas & tricks

- **Codec dependence.** Requires access to codec metadata; raw frames from, e.g., a camera sensor need a transcoding step to produce the bit-cost signal.
- **Dense input beats on some benchmarks.** When every frame is information-dense, codec guidance has less to work with; the gains are concentrated on realistic (temporally sparse) video.
- **Transferability.** Paper uses OVO-Bench and StreamingBench; generalization to other video benchmarks still to be validated, but the mechanism is codec-agnostic in principle.

## Sources

- Paper: *TileStream: A Codec-Guided Omni Model for Offline and Streaming Video Understanding* — Liu et al., 2026 — https://arxiv.org/abs/2612.24502
