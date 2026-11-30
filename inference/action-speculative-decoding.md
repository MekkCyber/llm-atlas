# Action-level Speculative Decoding

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Speculative decoding adapted to interactive video / world models. During the idle time between user actions, the model speculatively generates a video continuation **for each candidate action in a configured set**. When input arrives, the matching branch is committed and the others are dropped. First demonstrated by **ShowNow** (2026): a 5B world model sustains 480p at 16 fps with 8 prepared action-futures on a single H100.

**Prereqs:** [_speculative-decoding](_speculative-decoding.md)
**Related:** [../multimodal/README.md](../multimodal/README.md)

---

## What it is

An interactive world model has to answer "given state $s_t$ and user action $a_t$, show the next frame" in near-real-time. Naively, the pipeline is serial: receive $a_t$ → run the generator → display the frame. Between $a_t$ and $a_{t+1}$ the GPU is idle, waiting on the user's reflexes.

Action-level speculation treats the K candidate actions in the action set as *drafts*. During the idle window the model enumerates them and generates K parallel continuations. When $a_t$ actually arrives it indexes into the precomputed branches, commits that one, and discards the others. Unlike token-level speculation, there is no rejection sampling — the "verifier" is just the user picking the branch.

## How it works

For an action set $\mathcal{A}$ of size K (ShowNow uses 1–8):

1. **Idle preparation.** At time $t$, before $a_t$ is known, start K parallel generation branches, each conditioned on $(s_t, a^{(k)})$ for $a^{(k)} \in \mathcal{A}$.
2. **Fine-grained commit points.** Rather than generate a full future, each branch emits frames at a configurable commit interval. "Fine-grained" means frequent commits: a branch that has produced $m$ frames can still be swapped out when input arrives.
3. **Action arrival.** When $a_t$ is received, select the branch $k^*$ such that $a^{(k^*)} = a_t$. Commit all frames that branch has produced since the last commit point; display them.
4. **Garbage collect.** Cancel the other K−1 branches and reclaim their KV / state.
5. **Restart.** Spawn K new branches rooted at the newly committed state for time $t+1$.

GPU utilization during idle time is the whole budget: with K branches, the compute workload is roughly K× one branch, which must fit on-device in parallel.

## Why it matters

Serial playback caps interactive video / world models at round-trip latency = frame-generation time. The idle window between user actions is dead weight in that scheme. Speculation fills it with useful work. The cost is K× compute during idle, which is exactly the time a non-speculative scheme wasted anyway.

In numbers (ShowNow, 2026): a 5B world model sustains **480p @ 16 fps with 8 prepared futures on one H100**, and median input-to-display latency on ViZDoom drops materially versus a non-speculative baseline.

## Gotchas & tricks

- **Action set must be enumerable.** Discrete input (game pads, UI clicks) works; continuous input (mouse position, joystick float) does not without quantization into a draft-friendly set.
- **K× memory, not K× FLOPs is the usual limit.** Each branch has its own KV state; the memory wall caps K before compute does.
- **Fine-grained commits trade visual fidelity.** The model has less time per frame when branches update frequently; the authors note some long-horizon-consistency cost.
- **Mispredicted-action storm.** If the user keeps picking actions outside the predicted set, you degrade to naive serial decode — no gain.
- **Branch pruning.** A smart implementation prunes low-probability action branches early (same logic as beam pruning), spending the freed compute on the remaining ones.
- **State explosion for long horizons.** Chaining action speculation across $n$ user inputs blows up as $K^n$ if you try to look ahead multiple user steps; practical systems stay one input ahead.

## Sources

- Paper: *ShowNow: Fine-Grained Speculative Streaming for Responsive World Models* — Fang, Shou, 2026 — [arXiv:2611.34693](https://arxiv.org/abs/2611.34693).
- Related: *Fast Inference from Transformers via Speculative Decoding* — Leviathan et al., 2023 — the token-level ancestor.
