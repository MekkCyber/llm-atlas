# Speech Tokenization

*Taxonomy — how to discretize continuous speech into tokens suitable for a language-model-style speech generator.*

**TL;DR:** A speech language model needs a tokenizer that trades off three things: **acoustic fidelity** (the decoded audio sounds right), **semantic structure** (linguistic content is cleanly separable so the LM can learn it), and **bitrate** (tokens per second — directly limits sequence length and training cost). The modern design space splits into *acoustic-only* codecs (Encodec, SoundStream), *semantic-only* tokenizers (self-supervised K-means over SSL features), and *hybrid* schemes that couple both. The newest hybrids (BiSAT, 2026) reach competitive quality at single-stream low bitrate without needing a frozen semantic teacher.

**Related taxonomies:** [../fundamentals/_tokenization.md](../fundamentals/_tokenization.md) — text analogue; same role in the LM stack, different content.
**Depth files covered here:** [bisat](bisat.md)

---

## The problem

Raw audio is 16–48 kHz × 16 bits per sample — hundreds of thousands of values per second. No autoregressive LM can condition over that at useful context length. A speech tokenizer collapses audio into a discrete token stream ideally ≤ 50–100 tokens per second, while preserving enough structure for the LM to learn fluent generation and enough fidelity for a decoder to reconstruct intelligible audio.

The deep tension: **semantic information** (what words were said) lives at low rate (~10 bits/sec); **acoustic detail** (speaker, prosody, timbre) requires far higher rate. A single quantizer forced to serve both is either lossy on words or wasteful on audio.

## The shared pattern

Every speech tokenizer is some combination of:

1. **An encoder** — convolutional or transformer, mapping audio → continuous frames at a chosen rate.
2. **A quantizer** — vector quantization (VQ), residual VQ (RVQ), or finite-scalar quantization (FSQ) that discretizes each frame into one or more codes.
3. **A decoder** — maps codes back to audio (GAN vocoder, flow-matching, diffusion).
4. **(Optional) semantic conditioning** — a loss that forces one of the streams to align with a frozen SSL model (HuBERT, WavLM) so linguistic content is recoverable.

Design choices sit on two axes: **how many streams** (single-code-per-frame vs residual-stack) and **where semantics comes from** (implicit, learned jointly; or explicit, distilled from a frozen teacher).

## Variants

| Technique | Streams | Semantics source | Notes |
| --- | --- | --- | --- |
| Encodec / SoundStream | Residual VQ (8 streams) | Implicit | High fidelity, high bitrate, weak semantics. |
| WavLM-K-means | 1 stream | Explicit (frozen SSL teacher) | Clean semantics, poor fidelity. |
| SemantiCodec | 2 streams (semantic + acoustic) | Hybrid | Semantic stream from teacher, acoustic from VQ. |
| SpeechTokenizer | RVQ with semantic distillation on 1st layer | Hybrid | Semantics capped by teacher. |
| Mimi (Moshi) | 1 stream, joint training | Joint | Trains tokenizer and LM together. |
| [bisat](bisat.md) | 1 stream, shared index across 2 branches | Joint (no teacher) | BiSAT, 2026 — removes teacher cap. |

## How to choose

- **Need tightest single-stream bitrate with best quality (2026 default):** BiSAT or Mimi-style joint-trained tokenizers.
- **Need fidelity and don't care about bitrate:** Encodec with 8-stream RVQ — the audio reference.
- **Need clean linguistic content at low bitrate (ASR, speech translation):** WavLM-K-means. Acoustic quality is secondary.
- **Need both and are willing to carry two streams:** SemantiCodec-style hybrids.
- **Training a speech LM for TTS:** a single-stream tokenizer at ~50 Hz is the sweet spot — low enough sequence length, high enough quality.

## Adjacent but distinct

- **[Text BPE](../fundamentals/_tokenization.md)** — same role in the stack; direct content is text not audio.
- **Image VQ (VQ-VAE, VQGAN)** — same quantization machinery, applied to image patches.
- **Audio codecs (Opus, EVS)** — engineering-optimized for bitrate only, no LM pairing.

## Sources

- Paper: *SoundStream* — Zeghidour et al., 2021.
- Paper: *Encodec* — Défossez et al., 2022.
- Paper: *SpeechTokenizer* — Zhang et al., 2024.
- Paper: *Moshi / Mimi* — Défossez et al., 2024.
- Paper: *BiSAT: Bidirectionally Aligned Semantic-Acoustic Tokenization* — Wang, Okada, 2026 — [arXiv:2611.30723](https://arxiv.org/abs/2611.30723).
