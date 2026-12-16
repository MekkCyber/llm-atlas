# API World Bench
*Depth — benchmark for causal/physical intelligence in video generation, introduced alongside HiDream Video.*

**TL;DR:** A benchmark that scores video-generation models on *causal and physical* intelligence rather than perceptual fidelity. Released with HiDream Video; headline scores are **62.4** for HiDream-O1-Video (a native text-video-audio generator trained with multimodal-reward RL) and **82.7** for HiDream-A1 (an agentic, programmable world with persistent memory). Positions "did the generated video obey physics and causal dependencies?" as a first-class metric alongside aesthetic quality.

**Prereqs:** [../multimodal/README.md](../multimodal/README.md)
**Related:** [math500.md](math500.md), [ifeval.md](ifeval.md)

---

## What it is

A video-generation evaluation suite that queries models with prompts whose correct realizations require consistent *physical* dynamics (gravity, collision, fluid flow) and *causal* dependencies (an action in frame T has the right effect in frame T+k). Scoring is program-driven: each prompt ships with a set of checkable predicates (object persistence, trajectory sanity, cause-effect timing) that automated judges evaluate on the generated video.

Positioned as the video-side analogue of IFEval or MATH500 — a *capability* benchmark rather than a *quality* benchmark.

## How it works

For each prompt the evaluator produces:

- A set of ground-truth **predicates** the correct video should satisfy (e.g. "ball falls under gravity after t=2s", "object X remains visible between frames 10 and 30").
- A set of **causal expectations**: given that intervention A happens in frame F, outcome B should follow with expected delay Δ.

A judging pipeline runs these checks over the generated video — typically a VLM-powered predicate evaluator plus hand-written physics checks (object tracking, trajectory sanity). Model scores aggregate predicate pass rates across the benchmark; the headline **82.7 vs 62.4** gap between HiDream-A1 (agentic renderer with semantic state + memory) and HiDream-O1-Video (pure generative DiT) shows that explicit semantic bookkeeping beats pure pixel-level RL on causal consistency.

## Why it matters

Video-generation evaluation has been stuck in the FVD / aesthetic-quality / human-preference triangle. None of those measure whether a model has a *world model* under the hood. API World Bench is one of the first open benchmarks to give that signal a concrete number, and crucially it makes the gap between generative-only and agentic/programmable-world architectures legible. Expect it to anchor a wave of causal-consistency comparisons across Sora/Veo/Genie-class systems once the full benchmark is released.

## Gotchas & tricks

- **Predicate judges are LLM-leaky.** The automated predicate scorers rely on VLMs; their failure modes propagate into benchmark noise. Human spot-checks are still prudent.
- **Scoring rewards specific architectures.** Agentic-world systems with explicit semantic state have a structural advantage on causal predicates. The 82.7 vs 62.4 gap partly reflects the *measurement*, not just capability.
- **Not a replacement for aesthetic metrics.** A model can score high on API World Bench while producing visually unappealing video. Multi-metric reporting is recommended.
- **Release timing.** At paper time, only HiDream-A1 and the benchmark are being released; full reproducibility depends on downstream evaluator code availability.

## Sources

- Paper: *HiDream Video: Advancing Physical and Causal Intelligence from Native Generation to Agentic, Programmable, and Interactive Worlds* — HiDream.ai, 2026 — [arXiv:2612.22396](https://arxiv.org/abs/2612.22396)
