# Causal Parallel Decoding Distillation (Causal PDD)
*Depth — single-stage dual-teacher distillation for few-step autoregressive video diffusion.*

**TL;DR:** Autoregressive video diffusion models stream chunk by chunk with a KV cache but drift visually over long videos and need extra distillation stages to run few-step. Causal PDD distils in **one stage** from two teachers simultaneously — a *causal* teacher for streaming consistency, a *bidirectional* teacher for sample quality — and adds a learnable KV compressor + selector so attention cost stays bounded on long rollouts.

**Prereqs:** [README.md](README.md), [../inference/README.md](../inference/README.md), [../post-training/_post-training.md](../post-training/_post-training.md)
**Related:** [../architectures/mla.md](../architectures/mla.md), [../fundamentals/attention.md](../fundamentals/attention.md)

---

## What it is

A distillation recipe for autoregressive video diffusion models (few-step DiT-style generators that produce video chunk by chunk, conditioning each new chunk on a KV cache of earlier frames). It replaces the common two-stage "trajectory-match a teacher on the student's rollouts, then do extra fix-up distillation" pattern with a single stage that gets quality *and* streaming consistency at once.

## How it works

- **Dual teachers.**
  - *Causal teacher*: matches the student chunk-wise along the autoregressive trajectory the student will see at inference time. Teaches temporal consistency.
  - *Bidirectional teacher*: matches a window-wise distribution with access to future frames. Teaches sample quality the causal teacher cannot provide.
  Combined via a weighted loss on each student rollout.

- **Single-stage training.** No separate "fix-up" distillation phase — both teachers are active throughout.

- **Learnable KV compressor + selector.**
  - *Compressor* folds older frame KV entries into a lower-dimensional summary.
  - *Selector* retrieves the entries most relevant to the current chunk.
  Together they bound attention cost over long horizons without dropping distant context outright.

## Why it matters

- **Real-time few-step video** without the sample-diversity collapse typical of on-policy distillation.
- Reported SOTA on text-to-video, camera-controlled image-to-video with viewpoint revisits, and depth-conditioned video-to-video.
- The KV compressor + selector pattern transfers to *any* long-context autoregressive model — not just video — where quadratic attention would otherwise cap the horizon.

## Gotchas & tricks

- Balancing the two teachers' loss weights is the main training knob; weighted equally, the bidirectional teacher tends to dominate early and hurt streaming consistency.
- The KV compressor is learned jointly with the student; if the compressor saturates early (reports distant frames all look the same), the selector has nothing to pick and long-horizon consistency reverts to the baseline.
- At inference, the compressor + selector add a small overhead that only pays off past a horizon where naïve attention would cost more.
- Dual-teacher distillation is only cheap if a bidirectional teacher is already available — training one from scratch doubles the pre-distillation cost.

## Sources

- Paper: *Causal Parallel Decoding Distillation for Few-Step Autoregressive Video Generation* — Liu, Shen, Liu, Berner et al., 2026 — [arXiv:2612.27215](https://arxiv.org/abs/2612.27215)
