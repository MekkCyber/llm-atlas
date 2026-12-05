# Diffusion speculative decoding (draft-and-correct)

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Port speculative decoding from autoregressive LLMs to **diffusion action models**. A small LoRA **draft student** proposes a full action chunk from the teacher's cached features in one pass; the frozen teacher then verifies with **one batched call** that either refines an accepted draft or redraws a rejected one. Introduced by **SpecWAM** for robot world-action models. Keeps the teacher distribution exact (bit-invariant execution) at up to 23.7× faster inference.

**Prereqs:** [speculative-decoding](speculative-decoding.md), [_speculative-decoding](_speculative-decoding.md)
**Related:** [fp8-training](../pre-training/fp8-training.md) (bit-invariant execution engine)

---

## What it is

Diffusion-based world action models (WAMs) emit robot action chunks through ~10 denoising steps per chunk, which is the latency wall for real-time control. Autoregressive speculative decoding doesn't directly apply — there are no next-token probabilities to compare — but the *idea* does: cheap proposal, expensive verification, exact match to the target.

SpecWAM is the first instantiation: a **draft-and-correct** scheme for action chunks.

## How it works

Let $T$ be the frozen teacher (a ~10-step denoiser) and $S$ a lightweight LoRA student (3.3M params) trained on top of $T$'s features.

```
# Standard teacher inference
for step in 1..N:
    x = T.denoise_step(x, step)
return x

# Draft-and-correct (SpecWAM)
features = T.cache_features(observation)    # one target forward
draft    = S.propose_chunk(features)        # single pass, cheap
score    = T.check(draft, features)         # one batched teacher call
if score.accepts(draft):
    return T.refine_one_step(draft)         # single-step refinement
else:
    return T.redraw(features)               # fall back to full N-step
```

Key choices:
- **Student reads teacher's cached features**, not just the raw observation — the student piggybacks on the expensive part the teacher already did.
- **Verification is a single batched teacher call**, not 10 sequential denoising steps. This is where the speedup comes from.
- **Bit-invariant execution engine.** The acceptance check and the fallback use the exact same floating-point kernels as the teacher, so an accepted draft produces an output indistinguishable from running the teacher.

LoRA parameters: 3.3M. Training compute: **under one GPU-hour**.

## Why it matters

- **Real-time robot control** was gated by the ~10-step diffusion denoising loop. 23.7× speedup moves this from "offline test" to "deploy on-robot."
- **No teacher retraining.** The teacher is frozen; only a small LoRA adapter is trained. Any production WAM becomes "spec-decoded" with minimal effort.
- **Exact behavior** when accepted — bit-invariant execution means no behavioral regression from distillation artifacts.
- **Draft-and-correct generalizes.** The framework (LoRA student reads cached features, teacher batched-verifies) applies beyond action models to image and video diffusion — an open direction.

## Gotchas & tricks

- **Acceptance threshold is a knob.** Loose acceptance gives bigger speedup but occasional divergence; tight acceptance gives exact behavior but more fallbacks. The paper's default is calibrated on RoboTwin/LIBERO.
- **Bit-invariant engine isn't free.** Standard mixed-precision kernels break the invariance; you need to match the teacher's exact fp16/bf16 schedule on the student path.
- **Scaling with teacher step count.** The 23.7× is specifically vs. a 10-step teacher. The speedup shrinks as teacher step count drops (already-fast teachers have less to amortize).
- **Student training on cached features** means the student is tightly coupled to a specific teacher — you cannot transfer a SpecWAM student across teacher versions without retraining.

## Sources

- Paper: *SpecWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding* — Yuye Li, Ruoyu Qi, Wenguan Wang et al. (Zhejiang Univ. + AgiBot + Sun Yat-sen), 2026 — [arXiv:2612.05210](https://arxiv.org/abs/2612.05210).
- Background: *Fast Inference from Transformers via Speculative Decoding* — Leviathan et al., 2023 — the autoregressive precursor whose draft/verify shape SpecWAM adapts.
