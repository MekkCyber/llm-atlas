# Poisson-Kernel Attention Initialization
*Depth — a closed-form, hyperparameter-free init that gives RoPE attention heads a local-to-global lookback spread at step 0.*

**TL;DR:** With standard initialization, RoPE attention heads start with approximately uniform attention over past tokens. In sparse MoE pretraining, that uniform pattern starves shallow routed experts — the gradient signal is averaged across positions, the router can't differentiate, and shallow experts never specialize. Poisson Init sets per-head rotary biases drawn from RoPE's own frequencies so heads start with a **Poisson-kernel attention pattern** (short-to-long lookback windows), then rescales output projections to match the variance of uniform attention. **5B MoE** reaches baseline loss with **18–39% fewer tokens**.

**Prereqs:** [attention](../fundamentals/attention.md), [rope](../fundamentals/rope.md), [_moe](_moe.md)
**Related:** [multi-head-attention](multi-head-attention.md), [deepseek-moe](deepseek-moe.md), [aux-loss-free-balancing](aux-loss-free-balancing.md)

---

## What it is

A one-time initialization procedure for attention + MoE, not a new architecture. Two moving parts:

1. **Per-head rotary bias** chosen so that head $h$'s attention logit $q \cdot k_t$ becomes $\propto \cos(\omega_h \cdot \Delta t) \cdot$ (content term) at step 0, giving each head a characteristic lookback scale $1/\omega_h$ from RoPE's spectrum.
2. **Output-projection rescale** so the variance of the layer's attention output at init matches the uniform-attention baseline — preserves signal magnitude so downstream layers see a familiar distribution.

Result: at step 0, different heads already weight past tokens with different Poisson-shaped kernels (short, medium, long). Routed MoE experts downstream see differentiated inputs and can start specializing immediately.

## How it works

RoPE applies a rotation of angle $\theta_i \cdot t$ to the $i$-th query-key dimension pair at position $t$. Introduce a **per-head bias** $\phi_h$ added inside the rotation:

$$
R_t^{(h,i)}(\theta_i t + \phi_{h,i})
$$

Choose $\phi_h$ across heads from RoPE's own $\theta$ spectrum so attention logits at init have the form

$$
\langle q, k_t \rangle_{\text{init}} \approx \sum_i \cos(\theta_i \Delta t + \phi_{h,i})
$$

which integrates to a **Poisson kernel** $(1 - r^2)/(1 - 2r\cos\Delta t + r^2)$ for suitable $r = r(h)$ — a well-conditioned family of local-to-global lookback shapes.

Finally, rescale $W_O^{(h)}$ by a constant chosen so the output variance equals that of uniform attention. No hyperparameters.

## Why it matters

- **Fixes a structural MoE failure.** With uniform init, shallow routed experts receive near-identical averaged activations; the router's gradient is noise, experts collapse to the shared expert or die. Poisson Init breaks that symmetry at step 0.
- **Compute saving.** 18–39% fewer pretraining tokens to match baseline loss on a 5B MoE is a large single-knob improvement.
- **Drop-in.** No hyperparameters, no new parameters, no new losses. Any RoPE attention stack can adopt it.

## Gotchas & tricks

- **Only matters when heads start uniform.** Models with learned relative biases (ALiBi-style) already break head symmetry at init; the gains shrink.
- **Variance rescale is load-bearing.** Skipping the $W_O$ rescale changes the magnitude of layer outputs; later layers assume the uniform-attention scale, and removing the rescale regresses training.
- **Dense transformers see smaller gains.** The dramatic improvements come from fixing router starvation; a dense model benefits mainly from faster feature specialization.

## Sources

- Paper: *Poisson-Kernel Attention Initialization for Sparse MoE Pretraining* — Song et al., 2026 — https://arxiv.org/abs/2612.12933
