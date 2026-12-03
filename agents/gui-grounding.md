# GUI Grounding
*Depth — turn a natural-language instruction into a precise click/tap coordinate on a rendered interface, under a visual-token budget.*

**TL;DR:** The subproblem every GUI agent faces: map `("Open the second contact")` plus a screenshot to pixel coordinates (or a widget bbox). Modern grounders do it in a single VLM forward pass on a *downsampled* screen representation — typically 1,000–3,000 visual tokens for a full HD mobile screen — with the model emitting the coordinate directly. Quality is driven by (a) the visual-token budget, (b) training data of (screen, instruction, coord) triples, and (c) decoupling grounding from planning.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md), [../multimodal/README.md](../multimodal/README.md)
**Related:** [../multimodal/README.md](../multimodal/README.md) · [../evaluation/README.md](../evaluation/README.md)

---

## What it is

A **grounder** takes `(screen_image, instruction)` and outputs `(x, y)` (or bbox + action type). It is the perception subsystem under any GUI agent that has to click, tap, or select — web, desktop, mobile, embedded.

Cascaded designs run captioning → element enumeration → action selection as three LLM calls. Single-pass grounders fuse all three into one VLM call that emits coordinates directly, which collapses latency and KV cost to the critical path of the agent loop.

## How it works

The modern recipe:

1. **Image compression.** Resize the screen so it fits a visual-token budget `B` (typical values 512–3,072). On mobile at a 1,280-token budget, a vertical HD screen is tiled at a specific aspect ratio to preserve legibility of UI labels.
2. **Projection.** Image patches → vision encoder → linear projector → `B` tokens appended to the LLM's prompt.
3. **Instruction + schema.** The LLM is prompted with a structured output schema, usually `{"x": …, "y": …}` for a tap grounder or `{"bbox": [...]}` for a widget grounder.
4. **Loss.** SFT on `(screen, instruction, coord)` triples. The coord is typically tokenized as plain integer strings or special coordinate tokens; both work.

Benchmarks: **ScreenSpot-v2** (grounded click accuracy on single screens) and **iOSWorld** (full-task pass rate in a vision-only observation harness, no a11y tree).

## Why it matters

- **Right primitive for agent loops.** A compact single-pass grounder can be stacked under a larger planner VLM: planner reasons, grounder emits the click. KV cost of the planner stays low because the grounder swallows the screen.
- **On-device possible.** Under a tight visual-token budget a 4B grounder can run on a phone-class GPU or NPU, which is the only way a mobile GUI agent runs fast enough to feel usable.
- **A11y-tree independence.** Grounders that work from pixels alone generalize across apps that break accessibility trees (games, custom-renderer apps, Flutter).

## Gotchas & tricks

- **Visual-token budget is load-bearing.** Below ~500 tokens, OCR of small labels fails; above ~3k, mobile latency becomes unusable. Sweet spot for HD mobile is ~1–1.5k.
- **Coordinates are *relative to the compressed image*, not the original resolution.** The runtime must rescale back. A silent bug class is forgetting the inverse transform.
- **Grounding ≠ planning.** Training one model to both plan and ground tends to hurt both. Decoupling (small grounder, bigger planner) is the common design.
- **Benchmarks lie about generalization.** ScreenSpot-v2 is single-screen; iOSWorld is multi-step. A grounder topping ScreenSpot can still fail iOSWorld because it can't recover from a wrong first tap.
- **Vision-only ≠ a11y-free in practice.** Many "vision-only" benchmarks still expose text positions via the simulator; check the harness.

## Sources

- Paper: *Manina-4B-HD-1.0: Single-Pass Mobile GUI Grounding at a 1,280-Token Visual Budget* — 2026, arXiv 2612.00985.
- Related: ScreenSpot-v2 benchmark, iOSWorld harness.
