# Code-as-Answer for Visual Reasoning

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Give an LLM-coding-agent a visual-reasoning task (one frame + a prompt asking "what happens next") and let it answer by **writing a program that renders the answer video**, rather than denoising pixels with a video model. Empirically beats frontier native-video models on VBVR-Pro-Bench (closed agents ~0.9, best video model 0.67). Separates **depictive** programs (analyze the image at runtime, then act) from **propositional** programs (hard-code the answer from the prompt).

**Prereqs:** [../post-training/rlvr.md](../post-training/rlvr.md)
**Related:** [../evaluation/livecodebench.md](../evaluation/livecodebench.md)

---

## What it is

A reframe of "video generation as visual reasoning": instead of training a pixel-level generator that implicitly reasons about state and physics, train (or just prompt) an **agent** that writes code calling a renderer (Blender, Three.js, OpenCV, matplotlib animation) to produce the answer video. The renderer is deterministic; the reasoning lives in the program.

## How it works

Given the input (one frame + text prompt), the agent:

1. **Reads the frame.** Often via an initial VLM call that extracts entities, positions, or state. This is the "depictive" step.
2. **Writes a program.** Python / JavaScript targeting a chosen renderer. The program either:
   - **Depictive mode:** analyzes the image at runtime (OpenCV, segmentation call) and produces a video grounded in the analysis.
   - **Propositional mode:** hard-codes the answer from the prompt alone, ignoring the image.
3. **Executes the program** in a sandbox to produce a video.
4. **Returns** the rendered video to the evaluator, which scores it with the benchmark's standard metric.

## Why it matters

- **Decomposes reasoning from rendering.** Pixel-level video models have to co-learn both; code-as-answer gets rendering for free from a deterministic engine.
- **Beats frontier pixel models at visual reasoning tasks.** On VBVR-Pro-Bench: closed-model agents 0.89–0.92, best video model 0.67 (one RL-trained model excepted). Even the best open-weight coding agent (GLM-5) at 0.572 beats every video model except the RL one.
- **Composable with tool use.** The program can call segmentation, depth, OCR, physics engines — anything available as a Python package. Video models can't.
- **Verifiable at training time.** The output is executable; this is a clean [verifiable-reward](../post-training/rlvr.md) environment for training reasoning agents.

## Gotchas & tricks

- **Renderer coverage limits what the agent can "answer".** If the task requires fluid simulation and your renderer has no fluid solver, you get a brittle answer regardless of model.
- **Propositional shortcut is a pitfall.** If the benchmark can be answered from the prompt alone, a code agent will do so and look smarter than it is. The paper's depictive-vs-propositional split exists to surface this.
- **Scoring must accept any renderer output.** A benchmark that pattern-matches specific rendered pixels against a reference will punish correct code; score at the semantic level (does the described event occur?).
- **Rendered artifacts leak information.** Font choice, axis labels, lighting cues can accidentally encode the answer. Evaluators should sanitize.
- **Latency vs pixel models.** Code-as-answer runs a compiler and a renderer; it's slower than a single diffusion pass for short clips. Pays off at long / complex clips where the pixel model would have to be enormous.
- **Not a replacement for native video generation.** For aesthetic / high-fidelity video (film, ads), pixel models still win. Code-as-answer is for *reasoning* video, not pretty video.

## Sources

- Paper: *Solve Vision with Code: Coding Agents Are Stronger Visual Reasoners Than Video Models* — Yu et al., 2026 — [arXiv:2611.34813](https://arxiv.org/abs/2611.34813).
- Related: *Visual Programming (VisProg)* — Gupta & Kembhavi, 2023 — static-image code-as-answer.
- Related: *ViperGPT* — Surís et al., 2023 — code-generation for VQA.
