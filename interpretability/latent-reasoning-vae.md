# Latent Reasoning Dynamics (KV-Cache VAE)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Compress a frozen LLM's KV cache trajectory during chain-of-thought into a low-dimensional latent via a trained VAE, then analyze that trajectory as a dynamical system. Reveals that autoregressive LLMs already perform a kind of **latent descent over error basins**, with specific tokens exploiting the gradient and others pushing against it to escape minima. RL post-training reshapes this basin structure: fewer basins, faster convergence to the ones correlated with correct answers.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md), [../post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md)
**Related:** [../post-training/_rl.md](../post-training/_rl.md)

---

## What it is

Chain-of-thought is usually analyzed at the *token* level — which tokens appear, in what order. That view misses the internal state the model actually operates on: the growing KV cache. **KV-cache VAE** treats this internal state as the real reasoning trajectory, and gives it a tractable geometric representation.

The claim the paper backs with this probe: standard autoregressive LLMs **already perform latent reasoning** — not in the "think silently then emit" sense, but in the sense that their KV-cache trajectory looks like **gradient descent over an error landscape**, with the model implicitly updating a working hypothesis as it generates.

## How it works

1. **Freeze the LLM**. Pick a reasoning model trained with CoT (and optionally with RL).
2. **Collect KV-cache slices** during generation across a diverse reasoning set — one slice per generation step.
3. **Train a VAE** to compress each slice into a low-dim latent. Objective: reconstruct the KV slice from the latent, with a KL to a Gaussian prior for smoothness.
4. **Dump a trajectory** per generation: a sequence of points in the latent.

What you then do with the trajectory:
- **Dynamical analysis**: look for basins, saddles, convergence rate. The paper shows trajectories tend to flow into basins associated with answer tokens.
- **Token attribution**: identify tokens whose latent-space step **exploits the error gradient** (descent) vs tokens that **push against** it (exploration, escape local minima).
- **Perturbation robustness**: injecting off-policy perturbations into the latent — trajectories largely recover their basin, i.e. the model self-corrects.
- **Inference-time scaling**: seed the latent with different perturbations and the model's completions diversify in a controlled way — each perturbation sends the trajectory toward a different basin, giving more varied *correct* answers under a fixed token budget.
- **Before/after RL**: RL post-training produces a measurably simpler landscape — fewer basins, faster convergence, basins more tightly tied to correct answers.

## Why it matters

- **Bridges mech-interp and reasoning-RL**: an observable ("basin structure in VAE latent") that changes *measurably* after RL. Candidate axis for understanding what reasoning RL is actually learning.
- **Practical inference tool**: latent perturbation becomes a controlled diversification mechanism — more useful than naive temperature increases, because perturbations respect the learned landscape.
- **Reframes CoT**: CoT tokens are *not* the computation, they are the trace. The computation is a latent descent; CoT tokens are the externalization that commits to a basin.

## Gotchas & tricks

- **VAE quality bounds the analysis**: a poorly trained VAE with high reconstruction error produces artifactual basins. Verify reconstruction FID / cosine before analyzing.
- **Which layers to tap**: late-middle layers carry the richest reasoning signal. Earliest layers are too token-local, final layers are too answer-aligned.
- **Per-task VAEs vs shared VAE**: a shared VAE across tasks is noisier but reveals cross-task structure; per-task VAEs are cleaner but miss generalization claims.
- **RL-induced simplification is not "fewer options"**: the basins shrink in number, but the surviving basins are more reliable. Don't confuse simplification with diversity loss.
- **Not a controller**: this is a probe, not an intervention. Trajectory-perturbation for diversification is the closest "use case", and it requires access to KV manipulation at inference time.

## Sources

- Paper: *Characterizing Latent Reasoning Dynamics in LLMs* — Prateek Humane, Supriyo Chakraborty, Atharv Naphade, Sabmit Sahu, Irina Rish — 2026 — [arXiv:2612.02425](https://arxiv.org/abs/2612.02425).
