# MarrBench
*Depth — a program-mediated benchmark that forces multimodal agents to commit to *dense output maps* via code, instead of calling vision tools.*

**TL;DR:** Multimodal agent benchmarks have been propped up by tool-call shortcuts — when the agent calls a specialist CV model for segmentation, the score grades the specialist. MarrBench forbids per-pixel tool calls: the agent writes a *program* that, re-executed without images, must reproduce a dense output map (edges, segments, depth, flow) matching hidden ground truth. 54 tasks across 8 families. Best current model (Gemini 4 Argon): 65.2/100. Coarse-vs-pixel gap of 14–36 points across every tested model — agents can name scene content much better than they can delineate it.

**Prereqs:** *(none)*
**Related:** [livecodebench.md](livecodebench.md) · [humaneval.md](humaneval.md) · [../multimodal/README.md](../multimodal/README.md)

---

## What it is

A benchmark targeting *native* multimodal perception, not tool use. Each task presents an image or scene and asks for a dense annotation map (segmentation, edge map, depth, optical flow, normals, etc.). The agent is allowed to see the image during generation, but it must emit a Python program that produces the output map. The program is then executed *without image access* and its output compared to hidden ground truth.

Scoring uses multiple checkpoints weighted toward exact pixel geometry. Coarse checkpoints (did the agent identify the main objects?) and pixel-level checkpoints (are the boundaries right?) are reported separately — the gap between them is the key diagnostic.

## How it works

1. **Task bank.** 54 tasks in 8 families covering classic vision primitives: boundary detection, saliency, segmentation (semantic/instance), depth, optical flow, surface normals, etc.
2. **Agent runs.** Given the image, the agent produces Python (no vision-API calls allowed). It may reason about pixels internally but all rendering goes through the program.
3. **Scoring.** Re-execute the program on a clean runtime; compare output to ground truth with multiple checkpoints.
4. **Metrics.** Overall score (0–100), per-family breakdown, and the coarse-vs-pixel gap.

## Why it matters

As VLMs get rolled into agent frameworks that wrap specialist tools, benchmarks that permit tool calls conflate the agent's own perception with its tool quality. MarrBench is a diagnostic for *native* multimodal perception at pixel granularity. The 14–36 point coarse-vs-pixel gap across all evaluated models is a sharp signal: 2026 frontier multimodal models recognize what's in an image but cannot precisely delineate it — a gap tool-call benchmarks hide.

## Gotchas & tricks

- Tasks must be unambiguous when stated in text (otherwise the program can't encode the intent). MarrBench curates for single-interpretation tasks.
- Allow enough compute budget in the program: scoring pure one-shot code fails when the agent needs iterative refinement; MarrBench budgets several tool-free refinement steps.
- Coarse checkpoints are easy — don't declare a model good from those alone. Pixel checkpoints are the hard signal.

## Sources

- Paper: MarrBench: Can Multimodal Agents Solve Classic Vision Tasks? — Xu, Zhai, Yang et al. — arXiv:2611.38006 — [AlphaXiv](https://www.alphaxiv.org/abs/2611.38006)
