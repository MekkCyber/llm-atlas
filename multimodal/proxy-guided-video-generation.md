# Proxy-Guided Video Generation

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Condition a video generator on a coarse **3D animated "blockout"** (simple meshes with per-frame poses) instead of only text or image. The proxy fixes layout, motion trajectories, camera, and event ordering; the generator fills in appearance. ProxyGenBench (2026) formalizes the evaluation into three independent axes — structural adherence, completion quality, and multimodal binding — and shows the axes trade off against each other.

**Prereqs:** [_flow-matching](_flow-matching.md)
**Related:** [long-horizon-video-generation](long-horizon-video-generation.md), [../evaluation/README.md](../evaluation/README.md)

---

## What it is

Text-to-video is underspecified: a prompt like "a cat knocks a glass off a table, then walks away" leaves orientation, trajectory, and timing to the model, which usually gets at least one wrong. "Proxy" conditioning replaces free-form text with a coarse 3D scene — spheres/boxes for objects, animated along specified paths, with a fixed camera trajectory and event timings. The generator's job becomes "render this scene realistically," which is a tractable image-to-video problem with strong temporal grounding.

## How it works

A proxy is roughly:

- **3D blockout.** Primitive meshes (or low-poly mesh approximations) for each tracked entity, placed in a world coordinate frame.
- **Trajectories.** Per-frame 6-DoF pose for each entity and the camera.
- **Event annotations.** Which multimodal signal (text segment, reference image, audio) is bound to which entity/frame span.

The generator — a video diffusion or video-flow-matching model — receives:

1. The **proxy render** (a stylized, low-fidelity video from the proxy),
2. The **original text / image / audio conditions**,
3. The **binding map** of which condition applies to which entity/frame span.

It outputs a photorealistic video aligned to the proxy in geometry and timing but free in appearance. In practice this is implemented as ControlNet-style conditioning on the proxy render plus an attention-level binding mechanism.

## Why it matters

- **Controllable video**, finally, at a level that supports pre-production use (filmmakers, game designers). Text-only control is too coarse to drive a shot sequence.
- **Separates authoring from rendering.** The proxy is cheap to make (minutes in Blender); the generator renders it. This mirrors how animation pipelines work and plugs in naturally.
- **Grounds temporal coherence.** Entities are tracked by id across frames, so appearance drift is a model problem rather than a specification problem.

## Gotchas & tricks

- **Too much proxy detail hurts.** ProxyGenBench shows that highly detailed proxies cause *reduced completion quality* — the model fights with the proxy's own artifacts instead of filling them in. Simple primitives outperform detailed meshes.
- **Structural adherence ≠ binding.** The model can follow the proxy's geometry perfectly and still attach the wrong entity to the wrong text. The three axes (structure, completion, binding) are independent — benchmark on all three.
- **Multimodal binding is the hardest axis.** Text/image/audio-to-entity attachment through a generator is not well-solved; current models score near chance on composite binding tasks.
- **Camera-only proxies are a useful special case.** If you only need to control camera (not entities), a proxy of just the camera trajectory is much cheaper and avoids the binding problem.
- **Proxy quality is an authoring cost.** A production proxy pipeline needs a rigging / layout step upstream of generation — this is where the user-facing product lives.

## Sources

- Paper: *ProxyGenBench: Benchmarking Proxy-Guided Video Generation* — Tang et al., CAS NLPR + Tencent, 2026 — [arXiv:2611.34457](https://arxiv.org/abs/2611.34457).
- Related: *ControlNet* — Zhang & Agrawala, 2023 — single-image structural conditioning.
- Related: *VBench* — video-generation benchmark without structural conditioning.
