# IDEdit — 4D Preservation Score for Video Editing
*Depth — a task-aware, geometry-grounded preservation score used as eval metric, data filter, and RL reward.*

**TL;DR:** Instruction-based video editing has a measurement problem: "did the edit change only what it should?" has no cheap, universal metric. IDEdit builds one by combining **spatial masking** (what should change), **monocular depth** (3D-consistent regions), and **optical flow** (temporally-consistent regions) into a per-region preservation score. The same score triples as (a) a benchmark metric, (b) a training-data filter, and (c) an RL reward for post-training. **AUROC 0.835** for detecting preservation failures across ~2K edited videos; filtering Kiwi-Edit's training data with IDEdit raises FiVE-Bench accuracy from **42.4% → 58.2%**.

**Prereqs:** [multimodal README](README.md)
**Related:** [post-training/rlvr](../post-training/rlvr.md), [tilestream](tilestream.md)

---

## What it is

A **4D-informed preservation score**: "4D" here means 2D images plus their depth and optical-flow signals, i.e., spatiotemporal geometry. The score asks whether an edit that was supposed to affect region $R$ left regions outside $R$ unchanged — along appearance, depth, and flow.

It's task-aware: the mask region $R$ is derived from the edit instruction (via grounding). Outside the mask, any change in appearance, depth, or flow between source and edit reduces the preservation score.

## How it works

For a (source video, edit instruction, edited video) triple:

1. **Instruction grounding → mask.** Produce a per-frame spatial mask $M_t$ of the region intended to be edited.
2. **Depth and flow extraction.** Compute monocular depth $d_t$ and optical flow $f_t$ for both source and edit.
3. **Per-region similarity.** Compare source vs edit on $\bar M_t$ (outside the mask) along:
   - RGB similarity (appearance preservation),
   - depth similarity (no spurious geometry change),
   - flow similarity (no spurious motion change).
4. **Aggregate.** Combine per-region similarities over time into a single scalar preservation score.

Three uses of the same score:

- **Eval.** AUROC 0.835 vs human judgments on ~2K edited videos.
- **Data filter.** Remove training samples whose IDEdit score is poor — filtered Kiwi-Edit gains +15.8 points on FiVE-Bench.
- **RL reward.** Used as a reward signal for RL post-training of video-editing diffusion models.

## Why it matters

- **Verifiable reward for video post-training.** The video domain has been reward-starved; RL/RLHF for editing largely relied on pairwise preferences. A geometry-grounded programmatic reward is cheaper and more reliable.
- **Dual role (filter + reward).** Same score can clean data up-front and shape the model during RL, amortizing the cost of defining it.
- **Interpretable failures.** Because the score decomposes into appearance/depth/flow, you can tell *why* an edit failed preservation, which the pure-RLHF route can't.

## Gotchas & tricks

- **Depth and flow are themselves learned.** Monocular depth estimators can be fooled; the score inherits those failure modes.
- **Mask grounding dominates.** Bad instruction grounding → wrong mask → score penalizes the correct behavior. Paper uses current state-of-the-art grounding, but this is the weakest link.
- **Reward hacking.** With the score as RL reward, models can learn to avoid depth/flow changes by refusing to edit motion-sensitive content; practical use needs a no-edit floor penalty.

## Sources

- Paper: *IDEdit: IDentity-Preserving Post-Training for Faithful Video Editing* — Huang et al., 2026 — https://arxiv.org/abs/2612.25016
