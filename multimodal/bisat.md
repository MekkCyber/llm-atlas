# BiSAT

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A speech tokenizer with **two branches** (acoustic and semantic) that share a **single quantizer index per frame**, so the output is a single low-bitrate code stream. Unlike SpeechTokenizer or SemantiCodec, BiSAT does **not** distill a frozen SSL semantic teacher — semantics are learned jointly, removing the teacher-quality ceiling. Pairs with an autoregressive text→speech LM and a flow-matching acoustic decoder for zero-shot TTS competitive with prior speech-LM baselines, using less training data.

**Prereqs:** [_speech-tokenization](_speech-tokenization.md), [../fundamentals/_tokenization.md](../fundamentals/_tokenization.md)
**Related:** [../multimodal/README.md](README.md)

---

## What it is

Prior semantic-acoustic tokenizers either run **two separate streams** (doubles the LM's sequence length) or distill a **frozen semantic teacher** into one stream (bounding semantic quality at the teacher's ceiling). BiSAT keeps the two-branch structure but shares the *quantizer index*: both branches produce continuous vectors at each frame, a single code book is indexed once per frame, and the two branches' outputs are forced to agree on which code is selected. The LM then sees one stream of codes at a low rate, and both branches can be read at decode time to reconstruct audio.

## How it works

For each frame $t$:

1. **Acoustic branch** encodes the raw waveform into a continuous vector $a_t$ with a CNN encoder optimized for reconstruction.
2. **Semantic branch** encodes the same waveform into a continuous vector $s_t$ with an encoder trained to preserve linguistic content (via a masked-prediction or contrastive objective, no frozen teacher).
3. **Shared-index VQ.** A single codebook $\mathcal{C}$ of size $V$. The quantizer selects one index $i_t$ per frame such that both $a_t$ and $s_t$ are well-represented by the paired codewords $(a_{i_t}, s_{i_t})$. In practice this is implemented as a VQ over a joint embedding plus **branch-specific decoders** $(\text{dec}_a, \text{dec}_s)$ that project the shared index back into each branch's space.
4. **Alignment loss.** An objective encourages $(a_t, s_t)$ to be mutually predictable from one another, so the single shared index captures both.
5. **Decoding.** A flow-matching acoustic decoder consumes the token sequence and renders audio; the semantic branch is also exposed so downstream tasks (ASR, speech translation) can read it directly.

### BiSAT-TTS stack

The paper builds a zero-shot TTS system:

- **Autoregressive LM** generates BiSAT token sequences conditioned on text (and reference-voice tokens for zero-shot cloning).
- **Flow-matching decoder** converts tokens → audio.

## Why it matters

- **Single stream, low bitrate, no teacher cap.** The three old trade-offs (fidelity, semantics, bitrate) that previous tokenizers only solved two of at a time.
- **Smaller data budget.** Matches or exceeds comparable speech-LM TTS baselines with less training data — the joint-training inductive bias is strong.
- **In-the-wild generalization.** Because semantics aren't pinned to a fixed teacher, BiSAT handles out-of-distribution speech styles better than teacher-distilled tokenizers.

## Gotchas & tricks

- **Shared-index VQ is finicky to train.** Naive shared quantizers collapse — most frames pick the same index. The paper uses standard VQ tricks (EMA codebook, codebook reset) but the shared-index variant needs extra care in warming up each branch independently before coupling.
- **Branch asymmetry.** The semantic branch's loss landscape is shallower than the acoustic branch's; balancing the two objectives is critical for not swamping semantics with reconstruction gradient.
- **Decoder is the quality ceiling.** Flow-matching decoders at this rate are new; a stronger decoder lifts BiSAT numbers further.
- **Code book size.** Too small ($< 2^{10}$) loses semantic nuance; too large wastes capacity. BiSAT reports a mid-range sweet spot (details in paper).
- **Not drop-in replace for Encodec RVQ.** Downstream code that expected 8-stream residual tokens needs refactoring to consume BiSAT's single stream.

## Sources

- Paper: *BiSAT: Bidirectionally Aligned Semantic-Acoustic Tokenization for Speech Language Models* — Wang, Okada (JAIST), 2026 — [arXiv:2611.30723](https://arxiv.org/abs/2611.30723).
- Related: *SpeechTokenizer* — Zhang et al., 2024 — the teacher-distilled predecessor.
- Related: *Moshi / Mimi* — Défossez et al., 2024 — the main contemporary joint-trained competitor.
