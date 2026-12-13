# Code as Pixels
*Depth — a training-free framework where a vision-language coding agent edits the diffusion model's mid-sampling clean-latent estimate between denoising steps.*

**TL;DR:** During diffusion sampling, a frozen VLM-coder decodes the predicted $x_0$ (the model's current guess of the clean image) into a visible picture, writes Python to edit specific pixel regions, and hands the edited $x_0$ back. The scheduler re-noises only the edited region, and sampling continues. This turns a frozen text-to-image model into a controllable scene editor without any training.

**Prereqs:** [README.md](README.md), [../agents/README.md](../agents/README.md)
**Related:** [README.md](README.md)

---

## What it is

A control strategy for diffusion models that treats the *intermediate clean estimate* $x_0^{(t)}$ as a first-class editable object. Classical guidance (classifier-free, ControlNet, prompt-tuning) acts on noise predictions or conditioning; **code-as-pixels** acts directly on the model's guess of the finished image, mid-sampling, through an external agent.

The agent is a vision-language coder (a VLM paired with a Python tool). It reads the current $x_0^{(t)}$, decides what should change (spatial layout, composition, element count), writes code that performs the edit on the pixel buffer, and returns. The diffusion scheduler then re-injects noise *only on the touched region* and resumes denoising from step $t$.

## How it works

At each pre-selected intervention step $t$ (typically a handful, not every step):

1. Decode predicted clean estimate $x_0^{(t)} = (z_t - \sigma_t \epsilon_\theta(z_t))/\alpha_t$.
2. Hand $x_0^{(t)}$ to the VLM-coder agent with the user prompt and an "is this on-track?" query.
3. If the agent decides to edit, it writes Python (OpenCV / PIL) against $x_0^{(t)}$ — move an object, duplicate, erase, recolour, inpaint a mask.
4. The edited image $\tilde x_0^{(t)}$ is re-encoded into latent space and partially re-noised to level $t$ in the edited region only.
5. Standard denoising resumes.

Because only the edited region is re-noised, unchanged content keeps its sampling trajectory and stays globally consistent.

## Why it matters

- **Training-free control.** Open-source state-of-the-art on 6 of 7 text-to-image benchmarks, matching or beating several proprietary systems on editing / multi-turn tasks without touching diffusion weights.
- **Agentic generation.** Decouples *what should be in the picture* (agent planning) from *how to draw it* (frozen diffusion). The agent can use tools, iterate, and even call external vision models for quality checks.
- Generalises the "control vector" paradigm from fixed conditions (edge maps, depth) to arbitrary executable edits.

## Gotchas & tricks

- Pick intervention steps when $x_0^{(t)}$ is legible enough to edit but late enough that the re-noise doesn't destroy it — mid-schedule works best in practice.
- Partial re-noise needs a soft mask around the edit; hard masks create seams that remain visible in the final image.
- A weak VLM-coder is a bottleneck: the diffusion model finishes fine but the agent proposes bad edits. Use the strongest available VLM, not the smallest.
- Expensive: multiple agent calls per image. Reserve for high-value prompts (editing, hard compositionality), not bulk generation.

## Sources

- Paper: *Code as Pixels: Language Model Programs for Better Image Diffusion* — Du et al., 2026 — [arXiv:2612.17346](https://arxiv.org/abs/2612.17346)
