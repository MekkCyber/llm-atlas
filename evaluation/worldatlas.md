# WorldAtlas
*Depth — unified large-scale benchmark for world generation with a long-horizon memory track.*

**TL;DR:** 5,000 image-conditioned world specifications, 960 memory inputs, 4,961 reference videos. 44 generative models scored on five axes: generative quality, spatiotemporal consistency, physical plausibility, controllability, and long-horizon memory. The headline finding is a recurring visual-fidelity vs world-consistency tradeoff — the top-ranked models on visual quality drop on consistency and vice versa, and current video generators fail the long-horizon memory track almost universally.

**Prereqs:** *(none)*
**Related:** [../multimodal/README.md](../multimodal/README.md) · [../agents/README.md](../agents/README.md)

---

## What it is

A benchmark targeting "world generation" rather than "video generation" — the system under test is required to produce not just plausible observations but a persistent world that those observations are consistent with. Introduced by Tian et al. (multi-institution, 2026).

- **World spec.** A conditioning image plus an action/goal trajectory describing how the world should evolve.
- **Reference videos.** 4,961 ground-truth videos for the specs, used both for direct comparison and to seed derived metrics.
- **Memory inputs.** 960 extra inputs that reappear later in the trajectory — the generator must remember them across many frames.

## How it works as an LLM/generation eval

- **Input.** An image + a textual world spec + optional memory inputs.
- **Output.** A generated video or 3D/4D world state stream matching the spec.
- **Metrics (five axes).**
  - **Generative quality** — FVD, FID, human preference.
  - **Spatiotemporal consistency** — cross-frame identity/pose/lighting coherence.
  - **Physical plausibility** — rule-based + learned-classifier scores on physics violations.
  - **Controllability** — correlation between spec parameters and generated behavior.
  - **Long-horizon memory** — a persistence check: an object introduced at frame $t$ must still be in the scene at frame $t + \Delta$ with matching identity.

## Why it matters

- **Decouples fidelity from consistency.** Prior video-gen benchmarks reward whichever model has higher FVD; WorldAtlas makes the fidelity-vs-consistency Pareto frontier visible.
- **Long-horizon memory as an explicit axis.** This is the dimension where video generators pitched as "world models" fail; naming it unlocks targeted research.
- **44-model baseline.** A large simultaneous sweep means a new submission can place against a grounded distribution of prior art.

## Gotchas & tricks

- **"World model" terminology is loaded.** The benchmark does not claim current models *are* world models — it measures the specific capabilities that word implies.
- **Physical-plausibility scoring is approximate.** Rule-based checks miss subtle physics violations; the learned classifier is trained on common failure modes and may miss novel ones.
- **Memory-input placement matters.** Long-horizon memory is tested at a fixed $\Delta$; models that fail at longer horizons are not penalized further in the headline.
- **Compute cost is high.** A full sweep across axes with reference comparisons is significantly more expensive than running FVD; expect partial submissions.

## Sources

- Paper: *WorldAtlas: A Unified Large-Scale Benchmark for World Generation toward World Intelligence* — Tian, Hou, Lin, Li, Yang, Wang, Zhang, Zheng, Zhang, Nguyen, Yang, Jin, Yang, Heide, Xiong, Xie, Li, multi-institution, 2026, [arXiv 2612.29238](https://arxiv.org/abs/2612.29238).
