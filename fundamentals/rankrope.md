# RankRoPE
*Depth — a pose-space variant of RoPE that encodes ordering along a camera trajectory instead of absolute frame indices.*

**TL;DR:** For world-model video diffusion, encoding each frame's absolute index with RoPE ties the model to the training-time frame grid: novel camera paths break at inference. RankRoPE replaces the frame index with a **rank** of the frame's pose along the trajectory, so the model learns an ordering, not a schedule. One model can then generate single-image exploration, sparse-view novel-view synthesis, and 3DGS enhancement at inference.

**Prereqs:** [rope](rope.md), [attention](attention.md)
**Related:** [sinusoidal-encoding](sinusoidal-encoding.md), [_positional-encoding](_positional-encoding.md)

---

## What it is

Rotary positional encoding (RoPE) rotates query and key vectors by an angle proportional to a scalar position. In language models that scalar is the token index. In video diffusion the natural choice is the frame index — but frame indices only have semantic meaning if the model always sees the same uniform frame schedule. RankRoPE replaces that scalar with a **pose rank**: the position of the frame's camera pose along the trajectory, sorted from start to end.

## How it works

Given a batch of frames with camera poses `P_1, …, P_N` along some trajectory:

1. **Project poses to a 1-D trajectory parameter** `τ_i` (e.g. arc length or cumulative rotation).
2. **Rank the frames** by `τ_i` — each frame gets an integer rank `r_i ∈ {1, …, N}`.
3. **Apply standard RoPE** with position `r_i` for frame `i`.

At inference, any set of poses on any trajectory maps to the same `{1, …, N}` rank space, which is what the model was trained on. Sparse-view, continuous-traversal, and single-image settings become **different rank distributions**, not different positional codes.

## Why it matters

- **Camera-generalization for free**: trained once on one distribution of trajectories, works on novel trajectories at inference without re-conditioning.
- **Enables camera-only training**: you don't need paired novel-view supervision to generalize across viewpoints — the ordering signal does the work.
- **Transferable idea** to any model that conditions on a continuous parameter (time, viewpoint, zoom, motion phase). Ranking makes the parameter *discrete and bounded* so RoPE's frequencies are well-matched.

## Gotchas & tricks

- The choice of trajectory parameterization (arc length vs. cumulative angle vs. physical time) matters — the rank must respect a semantically meaningful ordering.
- In WorldVerse the rank is combined with unified 3D rendering guidance (point clouds or 3D Gaussian Splatting) and bidirectional joint attention over frame-wise latents.
- Not a drop-in for text: text already has a meaningful integer index. RankRoPE is a specialization for continuous-pose conditioning.

## Sources

- Paper: *WorldVerse: Any Views To Compose, One World To Traverse* — Cao, Zhang, Zuo, Yin, Wu, Fan, Guo, Wang, Zhang, 2026 — https://arxiv.org/abs/2612.39578
- Background: *RoFormer* — Su et al., 2021 — https://arxiv.org/abs/2104.09864
