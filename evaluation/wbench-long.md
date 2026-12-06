# WBench-Long — Long-Horizon World Model Benchmark
*Depth — interactive world-model evaluation protocol from 1 minute to 1 hour, measuring generation length, pose drift, and place permanence separately.*

**TL;DR:** 840 first-person navigation sessions across 120 environments, running from one minute to one hour. Three failure modes become separately visible that short benchmarks collapse: generation-length truncation, rotation-error drift, and loss of place permanence across revisits. Across 17 open-weight models the paper finds many models stall within minutes and almost never recover prior places after restarts; the strongest model passes only **19.39% of revisits beyond 10 minutes**.

**Prereqs:** *(none)*
**Related:** *(none yet — would relate to a future `multimodal/world-models.md`)*

---

## What it is

An evaluation harness, not a dataset in the SFT sense. Each session is:

- A first-person navigation scenario (indoor rooms, urban streets, outdoor terrain).
- An **equal-duration inverse-action script** — the ground-truth action trace a human-piloted walkthrough would produce.
- Timed checkpoints at 1, 5, 10, 30, 60 minutes.

Three scored axes per rollout:

1. **Generation length.** Does the model keep producing frames at all, or does it hit an internal truncation / collapse?
2. **Pose coherence.** Local motion estimation computes the rollout's pose drift vs. the reference; rotation error accumulates faster than translation.
3. **Place permanence.** A gated revisit check: at each checkpoint, return to a previously-visited location and score whether the scene matches.

Gated revisit checks reject stationary or collapsed rollouts so a model that freezes cannot score high on revisit similarity.

## How it works

```
for session in benchmark:
    rollout = model.simulate(session.actions, duration=session.T)
    length_score      = fraction_of_frames_generated(rollout)
    pose_score        = 1 - mean_rotation_error(rollout, reference) / threshold
    revisit_scores    = [gated_revisit(rollout, checkpoint) for checkpoint in session.checkpoints]
    report(session, length_score, pose_score, revisit_scores)
```

Reporting is per-horizon, not an aggregate score — a model that is strong at 1 minute and broken at 60 is visible as a curve, not averaged into a single number.

## Why it matters

- Reveals that the properties making a world model useful for *agents* — place permanence, pose coherence — degrade well before the hour mark on every current open model.
- Separates generation length from quality: a model that keeps generating but drifts is diagnosed differently from one that truncates.
- Provides a usable protocol for the next wave of long-horizon world-model work (minute-scale rather than second-scale targets).

## Gotchas & tricks

- Pose drift is measured with local motion estimation, which has its own error floor; sub-threshold rotation errors should be read qualitatively, not as precise angles.
- Revisit gating is strict by design — a model that "cheats" by holding still gets zero, not high similarity.
- 17-model coverage is open-weight-only; frontier closed models are not benchmarked, and extrapolation is not warranted.
- At 60 minutes some sessions push beyond practical generation budgets (hours of GPU-time per rollout) — pick horizons to match your compute.

## Sources

- Paper: *WBench-Long: Benchmarking Interactive World Models from Minute to Hour* — Hu, Ren, Chen, Cao, Ding — Fudan University; Meituan Longcat Team — arXiv 2612.05396.
