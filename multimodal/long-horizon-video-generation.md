# Long-Horizon Video Generation via Agentic State Tracking

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Generate long, multi-shot videos by wrapping a per-shot video generator in a **multi-agent planner that tracks explicit story state** (characters, props, settings) across shots. A review agent diffs each produced shot against the intended state, turns discrepancies into concrete asset updates ("Active States"), and feeds them to the next shot. StateWeaver (2026) is the first clear instantiation.

**Prereqs:** [proxy-guided-video-generation](proxy-guided-video-generation.md)
**Related:** [../agents/README.md](../agents/README.md)

---

## What it is

End-to-end video models at 2025–26 scale stay coherent for 5–20 seconds, then drift: characters change clothes, backgrounds shift, props disappear. The brute-force fix (train on longer clips with ever-larger context) hits compute and data walls fast. Agentic state tracking takes the opposite route: **keep a structured world-state outside the model**, generate one shot at a time, and use a planner to carry state across cuts.

## How it works

The system has three roles:

- **Planner.** Reads the script / storyboard and produces a shot list, each shot annotated with required entities, their states, and continuity constraints.
- **Renderer.** A standard video generator (text-to-video or image-to-video), conditioned on the current shot's spec and on reference assets for each entity.
- **Reviewer.** After each shot is generated, inspects it (via a VLM or a dedicated classifier) for discrepancies from the required state: wrong character identity, wrong location, missing object, etc.

The novel piece is the **Active State** object: the reviewer does not just flag "shot is wrong" — it converts each discrepancy into a concrete asset update (a new reference image for an entity, a corrected pose, an updated background). The planner inherits these active-state updates into the next shot's spec. This closes the loop without retraining the renderer.

Hierarchical Collaboration adds multiple layers of coordination — entity-level, shot-level, scene-level — so updates fire at the right granularity (a chair appearing in a scene is a scene-level update; a character raising their arm is a shot-level update).

## Why it matters

- **Enables genuinely long videos** (minutes, not seconds) by sidestepping the context-length wall.
- **Composable with any renderer.** As the per-shot generator improves, the agentic layer still provides the continuity it can't.
- **Explicit state is debuggable.** You can look at the state and say "the character's shirt color is wrong" — you cannot interrogate the hidden state of a monolithic video model.
- **Natural authoring UX.** Editors can inject state updates manually ("now change the setting to night"), which ends up looking like directing.

## Gotchas & tricks

- **Reviewer failure cascades.** If the review step misses a discrepancy, it propagates into every subsequent shot. The paper trains a dedicated review model rather than relying on a general VLM.
- **Reference-image staleness.** Active-state updates stack over time; the reference set for each entity grows. Need a retrieval / summarization step at scene boundaries to avoid context bloat.
- **No automatic scene transitions.** The planner has to detect when to reset state (new scene) versus carry it (same scene). This is an underspecified part of the system and currently requires script annotation.
- **Per-shot inference cost scales with shot count.** For a 5-minute video with 50 shots you pay 50× a short-clip generation plus review overhead. Still cheaper than a 5-minute context, but non-trivial.
- **Works only where state is factorable.** Scenes with many interacting entities or ambient effects (crowds, particles, weather) are harder to decompose into per-entity state.

## Sources

- Paper: *StateWeaver: Multi-Agent Coordination of Story-State Transitions for Long-Horizon Video Generation* — Zhang et al. (Nankai U. / JD), 2026 — [arXiv:2611.34290](https://arxiv.org/abs/2611.34290).
- Related: *VideoStudio / MovieGen* — monolithic long-video generators at the end of the "just train longer" path.
