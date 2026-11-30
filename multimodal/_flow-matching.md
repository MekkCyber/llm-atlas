# Flow Matching

*Taxonomy — training generative models by regressing a velocity field between a simple prior and a data distribution, then integrating it to sample.*

**TL;DR:** Flow matching generalises diffusion: instead of learning a reverse-noise denoiser, learn a **velocity field** $v_\theta(x_t, t)$ whose integration from prior to data transports noise into samples. Training is a plain regression (no SDE score matching), sampling is ODE integration (deterministic, fewer steps than diffusion), and the class now dominates image, video, and audio generation. Variants differ in the choice of probability path (linear, variance-preserving, hierarchical) and in how they factor the path through pretrained representations.

**Related taxonomies:** (none yet; adjacent to diffusion, no diffusion taxonomy exists yet.)
**Depth files covered here:** [revflow](revflow.md)

---

## The problem

Diffusion models train by score matching on a reverse-time SDE; sampling needs many SDE steps and the forward noising is fixed by choice of noise schedule. This is both slow at inference and awkward to adapt when you want to generate in a *non-pixel* space (semantic features, latents, hierarchies). Flow matching replaces the SDE view with a plain ODE: learn the velocity $v_\theta$ along any probability path you can specify, regress $v_\theta$ to the known target velocity, sample by integrating.

## The shared pattern

Every variant specifies:

1. **A prior $p_0$** — usually $\mathcal{N}(0, I)$ at $t=0$, sometimes a pretrained-representation distribution.
2. **A target $p_1$** — the data distribution at $t=1$.
3. **A probability path $p_t$** interpolating them, with a known velocity $u_t(x) = \mathbb{E}[\dot{x}_t \mid x_t]$.
4. **A regression objective** $\mathcal{L} = \mathbb{E}_t \| v_\theta(x_t, t) - u_t(x_t) \|^2$.
5. **A sampler** — Euler, Heun, or Runge–Kutta integration of $\dot{x}_t = v_\theta(x_t, t)$.

The critical insight: $u_t$ can be computed in closed form for the easy case where $x_t$ is a simple interpolation of $x_0 \sim p_0$ and $x_1 \sim p_1$ (e.g. linear interpolation → straight paths → "rectified flow").

## Variants

| Technique | Probability path | Advantage | Notes |
| --- | --- | --- | --- |
| Rectified Flow | $x_t = (1-t) x_0 + t x_1$ | Straightest paths → few steps | Liu et al.; the modern default. |
| Conditional FM | Same, condition on class/text | Same framework, with CFG | Standard for text-to-image. |
| Latent FM (SD3, FLUX) | Rectified flow in VAE latent space | Memory efficiency | Used in Stable Diffusion 3, FLUX. |
| Hierarchical / multi-stage FM | Two or more consecutive flows | Decoder fidelity + fast training | Generates coarse → fine. |
| [revflow](revflow.md) | Reverse-encoder hierarchy (deep → shallow features → pixels) | Keeps semantic FM speed, fixes decoder | RevFlow, 2026. |

## How to choose

- **Image generation default (2025+):** rectified flow in VAE latent space. FID parity with diffusion at a fraction of the steps.
- **Encoder-feature-space generation:** vanilla CFM in representation space + a separate decoder — fast training, but decoder fidelity caps FID.
- **Want encoder speed *and* decoder fidelity:** hierarchical / reverse-encoder FM (e.g. [revflow](revflow.md)).
- **Few-step distillation target:** start from a rectified-flow model; it's the easiest to distill because paths are nearly straight.

## Adjacent but distinct

- **Diffusion (DDPM / EDM)** — same expressive class, SDE framing. Mostly subsumed by FM for new models.
- **Consistency models** — few-step samplers trained to map noise directly to data; orthogonal to the choice of training loss.
- **Normalizing flows (RealNVP, Glow)** — closed-form invertible networks; a different mechanism entirely despite the shared "flow" word.

## Sources

- Paper: *Flow Matching for Generative Modeling* — Lipman et al., 2023 — [arXiv:2210.02747](https://arxiv.org/abs/2210.02747).
- Paper: *Rectified Flow* — Liu, Gong, Liu, 2022 — [arXiv:2209.03003](https://arxiv.org/abs/2209.03003).
- Paper: *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* — Esser et al., 2024 (SD3).
- Paper: *Generation as Reverse Encoding (RevFlow)* — 2026 — [arXiv:2611.34782](https://arxiv.org/abs/2611.34782).
