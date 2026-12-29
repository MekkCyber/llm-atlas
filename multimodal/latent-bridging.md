# Latent Bridging

*Depth — connecting a frozen LLM to a modality tower through low-rank additive projections instead of absorbing modality tokens into the LM vocabulary.*

**TL;DR:** The dominant multimodal recipe absorbs each new modality as tokens the LM has to learn. That forces retraining the LM every time the modality changes and causes representation drift across versions. **Latent bridging** keeps the LM frozen and inserts a small set of trainable **low-rank additive projections** between a lightweight modality tower and the LM's hidden space. Skydive Duo shows this reaches full-duplex speech dialogue at 160 ms first-audible latency on a frozen 27B base, outperforming a 130B "absorb-everything" baseline on several tasks.

**Prereqs:** [../fundamentals/attention](../fundamentals/attention.md)
**Related:** [../post-training/fine-tuning/README](../post-training/fine-tuning/README.md), [canonical-latent-hub](canonical-latent-hub.md)

---

## What it is

A **bridge** is a pair of low-rank matrices $(A, B)$ with $A \in \mathbb{R}^{d_m \times r}$ and $B \in \mathbb{R}^{r \times d_\text{LM}}$, where $d_m$ is the modality encoder's width and $r \ll d_\text{LM}$. Features from the modality tower $h_m$ are projected into the LM's residual stream as $h_m \cdot A \cdot B$, added rather than concatenated. A second bridge in the opposite direction reads LM activations back into the modality decoder's latent space.

The LM is frozen. Only the bridges (and sometimes a thin modality tower) train.

## How it works

1. Encode the modality (speech, video, etc.) with a lightweight dedicated tower.
2. At selected residual-stream layers of the LM, add bridged features into the hidden state before attention. The bridges' low-rank factorization keeps parameter count small.
3. At the LM's output side, read the final residual back through a reverse bridge into the decoder's latent space (TTS, action, etc.).
4. Train with an end-to-end task loss. Gradients flow through the bridges and the modality tower; the LM's weights are fixed.

Because the LM never sees discrete modality tokens, nothing in its vocabulary shifts, and the same LM checkpoint can serve many bridged modalities simultaneously.

## Why it matters

- **Decouples modality training from LM retraining.** New LM base model? Re-attach the same bridge-and-tower stack; no modality retraining if hidden widths match (or a cheap re-project adapter if not).
- **Scales to many modalities.** N bridges means N attachments to a single LM; prior "absorb into tokens" stacks need per-modality vocab and joint retraining.
- **Fast online inference.** Full-duplex speech needs tens-of-ms latency; bridging keeps the modality path short and LM-free when possible, enabling 160 ms first-audible response times reported by Skydive Duo.
- **Transfers across generative targets.** The same bridging motif has been shown to work for speech, video diffusion backbones, and robot action policies — a general cross-modal recipe rather than a speech-only trick.

## Gotchas & tricks

- **Bridge placement matters.** Inserting bridges at every layer is wasteful; mid-depth layers give the best quality/cost ratio. Skip bridges in the first and last few layers.
- **Rank is a real knob.** $r$ in the 32–128 range is typical for a 27B LM; too small underfits, too large approaches full fine-tuning cost.
- **Not a free lunch for generation quality.** Hard generative tasks (long free-form speech) sometimes still benefit from partially unfreezing the LM — but a bridge-only start is the right default.
- **Watch for interference between bridges.** Multiple simultaneous modalities can collide in the residual stream; gate each bridge on a modality-presence token.
- **Backward bridge symmetry.** The read-out bridge and read-in bridge don't have to be the same rank or placement — tune them separately.

## Sources

- Paper: *Bridge, Don't Swallow — Differentiable Latent Bridging for Drift-Free Multimodality and Full-Duplex Speech* (Skydive Duo) — Cui et al., 2026 — [arXiv:2612.27098](https://arxiv.org/abs/2612.27098).
- Background: LoRA — Hu et al., 2021 — the low-rank-adapter machinery bridges build on.
