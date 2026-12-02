# Semantic Forcing
*Depth — streaming video generation factored into a text-side semantic planner and a causal diffusion renderer.*

**TL;DR:** Monolithic causal video diffusion drifts on long horizons — scenes lose narrative coherence, objects pop in and out, instructions get ignored. Semantic Forcing splits the problem: an autoregressive LLM planner emits a stream of *semantic tokens* describing what should happen next (events, objects, actions), and a causal diffusion transformer renders video chunks conditioned on those tokens. A semantic-guided memory retrieves earlier context by meaning, not pixels. Trained on EventVid (~2.5M single-event + 245K multi-event clips).

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../post-training/_rl.md](../post-training/_rl.md)

---

## What it is

A two-stack streaming video generator:

- **Planner.** A language model (autoregressive) that conditions on user instruction + history and emits a sequence of discrete *semantic tokens* for the next event (object identities, actions, scene attributes). Operates one event ahead of the renderer.
- **Renderer.** A causal diffusion transformer that generates the next video chunk conditioned on current latent state + planner's semantic tokens + retrieved semantic memory.
- **Memory.** Earlier semantic tokens are stored and retrieved by similarity to the current plan, so narrative elements persist across many seconds of video without carrying the full pixel history.

## How it works

```
user prompt ──▶  planner: emit semantic tokens for event_{t+1}
                      │
                      ▼
retrieve semantic memory relevant to event_{t+1}
                      │
                      ▼
diffusion renderer: generate chunk_{t+1} | latent_t, semantic_{t+1}, memory
                      │
                      ▼
store semantic_{t+1} in memory
```

Training is supervised on EventVid: videos are annotated with event segmentations and semantic token sequences, so planner and renderer can be trained jointly or separately with teacher-forced semantic tokens.

## Why it matters

Causal video diffusion has been the bottleneck for interactive video — games, live streaming, world models. Decoupling *what happens next* from *how it looks* is the same move the agent community made years ago (planner + executor), now applied to generation. The semantic plan is a controllable surface: a game engine or user instruction can steer it directly; the renderer never has to re-derive narrative structure from pixels.

The EventVid dataset is the complementary artifact: supervised event-level annotations at this scale have been absent, and are what makes the planner trainable.

## Gotchas & tricks

- The semantic token vocabulary design is a choice: too coarse and the renderer has freedom to drift anyway; too fine and the planner becomes a video model itself.
- Planner + renderer must be sampled consistently — the renderer sees the plan a chunk before it needs to render it; mis-sync creates stutter.
- Memory retrieval is semantic-only; pixel-level consistency (face identity, exact texture) still needs the renderer to carry latent state across chunks.

## Sources

- Paper: Semantic Forcing: Unfolding Semantic Evolution for Streaming Interactive Video Generation — Zheng, Xu, Cai et al. — arXiv:2611.41909 — [AlphaXiv](https://www.alphaxiv.org/abs/2611.41909)
