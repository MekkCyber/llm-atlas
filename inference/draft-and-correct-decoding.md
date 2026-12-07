# Draft-and-Correct Decoding (SpecWAM)
*Depth — speculative decoding for diffusion heads that uses the teacher to correct and redraw, not just accept or reject.*

**TL;DR:** In world action models (VLA-style diffusion heads) with cached video features, the action expert still spends ten sequential denoising steps per action chunk — the dominant inference cost. Classic speculative decoding treats the draft and the teacher as alternatives: accept or reject. SpecWAM instead uses the teacher once per chunk to simultaneously **correct** accepted drafts and **redraw** rejected ones. A cache-aware draft student reads the teacher's cache and drafts a whole chunk in one pass; an in-batch check-and-redraw then noises the draft to a low *and* a high level and runs one teacher denoising step on each in a single batched call. 3.3M LoRA params, <1 GPU-hour training, up to 23.7× faster than the teacher.

**Prereqs:** [_speculative-decoding](_speculative-decoding.md), [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../pre-training/mtp.md](../pre-training/mtp.md)

---

## What it is

A drop-in inference recipe for diffusion action heads that already have a teacher with cached video features. Instead of discarding a rejected draft and resampling from scratch, SpecWAM treats *every* draft as a starting point that the teacher refines in a single batched step.

## How it works

For each action chunk:

1. **Cache-aware drafting.** A small student (3.3M LoRA params on top of the frozen teacher) reads the teacher's cached video features and produces a full draft chunk in one forward pass.
2. **Two-level noising.** The draft is noised to a *low* level $\sigma_\text{low}$ and a *high* level $\sigma_\text{high}$. Both versions are stacked into a single batch.
3. **One batched teacher step.**
   - On the low-noise copy: the teacher's single denoising step acts as a *correction* to an accepted draft.
   - On the high-noise copy: the same step effectively *redraws* a rejected draft from the starting distribution the teacher expects.
4. **Pick the winning branch.** An acceptance check (matched to the teacher's distribution) selects the correction or the redraw.

Net cost: one teacher inference call per chunk instead of ten. A bit-invariant execution engine keeps results reproducible.

## Why it matters

Collapses diffusion-head latency without changing the teacher architecture or retraining the base model. The 1 GPU-hour training budget makes it tractable for any VLA deployment that already has a teacher, and the "draft-then-correct-at-two-noise-levels" pattern likely transfers from action heads to text-to-image and text-to-video diffusion.

## Gotchas & tricks

- The draft must read the *teacher's* cache — a fully independent student loses alignment and the correction step wastes compute.
- Low and high noise levels must be picked relative to the teacher's noise schedule; the paper reports a modest sweep. Pick them wrong and the "correction" branch leaves the draft essentially unchanged.
- Bit-invariance matters in VLA deployments where actions feed a controller — small FP32 drifts between batched denoising calls can change behaviour chunk-to-chunk.

## Sources

- Paper: *SpecWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding* — Li et al., 2026 — [arXiv:2612.05210](https://arxiv.org/abs/2612.05210)
