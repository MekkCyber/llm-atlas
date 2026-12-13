# World-Model Foresight for Real-Time VLAs
*Depth — using a horizon-conditioned world model to predict the future observation, so a slow VLA plans from where the robot *will be*, not where it was when inference started.*

**TL;DR:** Vision-language-action models have per-step latency measured in seconds, which breaks real-time control. **WM4VLA** sidesteps this by running a small world model that forecasts the camera view at the moment the next action chunk will start. The VLA receives this predicted frame as its "current" observation, so by the time its output is ready, the forecast and the real world have aligned.

**Prereqs:** [README.md](README.md), [../inference/README.md](../inference/README.md)
**Related:** [README.md](README.md)

---

## What it is

A control-side fix for VLA inference latency. Instead of making the VLA faster, let the VLA plan from the *future* observation it will face when its plan lands. A horizon-conditioned world model turns the current observation + planned action into a predicted observation at horizon $H$ (the expected inference latency).

The VLA then conditions on this predicted frame, outputs an action chunk, and the chunk is executed starting at $H$. Because the plan was built against the state the robot has actually reached by then, the stale-observation gap disappears.

## How it works

Loop (per control cycle):

1. **Observe.** Current frame $o_t$ and robot state $s_t$.
2. **Forecast.** World model $W_\phi$ predicts $\hat o_{t+H} = W_\phi(o_t, a_{t:t+H}, s_t)$. The horizon $H$ is the measured VLA inference latency, conditioned on so one model covers variable latencies.
3. **Plan.** VLA $\pi_\theta$ takes $\hat o_{t+H}$ and emits an action chunk $a_{t+H:t+H+K}$.
4. **Execute.** The chunk is applied beginning at wall-clock time $t+H$, when the robot has naturally arrived at (approximately) $\hat o_{t+H}$.

Horizon conditioning means the single world model handles the latency spread of the VLA (edge cases, cache misses, variable prompts) without separate models.

## Why it matters

- **4.18 s → 31.3 ms** per step on a single RTX 4090, with the VLA unchanged. Reported on Kinetix, Meta-World, and a real conveyor-picking task.
- Generalises past tricks (action chunking, speculative decoding, distillation) that attack latency inside the VLA. Foresight attacks the staleness symptom instead.
- Clean separation of concerns: the world model is a small predictor; the VLA stays big and slow but useful again.

## Gotchas & tricks

- Forecast error at long horizons feeds back into bad plans — bound $H$ to one action chunk worth of time.
- The world model needs to know about its own prediction error; conditioning on predicted uncertainty helps the VLA fall back to conservative actions when $\hat o$ is unreliable.
- Doesn't help open-loop tasks or tasks where the environment changes faster than $H$.
- Train the world model on trajectories the VLA actually produces — a model trained on scripted trajectories won't generalise to VLA action distributions.

## Sources

- Paper: *Real-Time VLAs with World Model Foresight* — Bai et al., 2026 — [arXiv:2612.17132](https://arxiv.org/abs/2612.17132)
