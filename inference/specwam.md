# SpecWAM — Draft-and-Correct Decoding for World Action Models
*Depth — speculative decoding adapted to diffusion-policy inference: the draft and verify steps collapse into a single teacher forward pass.*

**TL;DR:** Robot world-action models (video-diffusion-backbone policies) spend roughly ten sequential denoising steps per action chunk, which dominates inference time. SpecWAM trains a small cache-aware **draft student** with ~3.3M LoRA parameters in under one GPU-hour. The student proposes the whole action chunk in one pass; a single **batched teacher call** then either lightly corrects accepted parts of the draft or redraws rejected parts from a noised copy. Up to **23.7× faster** than the 10-step teacher at matching task success on RoboTwin 2.0 and LIBERO, zero-shot on LIBERO-Plus.

**Prereqs:** [speculative-decoding](speculative-decoding.md)
**Related:** [_speculative-decoding](_speculative-decoding.md), [spancast](spancast.md)

---

## What it is

Classical speculative decoding treats draft and target as alternatives: the drafter proposes, the target either verifies and accepts or discards and runs its own forward. For diffusion policies this costs an extra denoising trajectory per rejection. SpecWAM instead runs **one teacher call that does draft and verify together**.

## How it works

Per action chunk:

```
1. Draft student S (LoRA on the teacher) produces a whole action chunk in a single denoising pass.
2. The teacher T runs ONE batched denoising step on:
     - S's draft (to check / lightly correct it)
     - a noised copy of S's draft (to redraw rejected parts)
3. A per-token accept/redraw mask decides, within the single T call, which part to keep
   and which to replace with the redraw.
```

Because draft and redraw share the same batched teacher call, the teacher cost does not multiply with rejection rate. The draft student is cache-aware — it reuses the teacher's KV / attention cache — so its forward pass is cheap. A **bit-invariant execution engine** keeps the draft's numerical trajectory close enough to the teacher's that acceptance stays high.

## Why it matters

- Fills a gap: speculative decoding ideas had been LLM-only; SpecWAM ports them to diffusion policies, whose denoising loop is the dominant cost.
- The draft student is 3.3M LoRA parameters trained in <1 GPU-hour — trivially deployable on top of any existing world-action teacher.
- Up to 23.7× end-to-end speedup is enough to run previously-batch-only policies interactively on a single GPU.

## Gotchas & tricks

- **Cache-aware draft** is necessary — a naive drafter without the teacher's KV reuse gives up most of the win.
- **Bit-invariant execution** matters: small numerical drift between draft and teacher states lowers acceptance rate; the engine quantises operations so the two agree deterministically.
- The paper reports zero-shot transfer to LIBERO-Plus, but diffusion policies are more input-sensitive than LLMs — expect acceptance rates to vary more across environments.
- Not a drop-in replacement for naive speculative decoding on LLMs — the draft-and-correct fusion assumes a diffusion-style denoising budget per output.

## Sources

- Paper: *SpecWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding* — Li, Qi, Ren, Zheng, Wang — Zhejiang University; Shenzhen Loop Area Institute; AgiBot — arXiv 2612.05210.
