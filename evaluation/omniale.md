# OmniALE — Omni Agents' Last Exam

*Depth — a verifier-gated, deliverable-graded benchmark for long-horizon omni-modal agents.*

**TL;DR:** OmniALE is an 88-task benchmark for omni-modal agents that must operate real creative software (video, audio, design, scientific) with sight and sound both essential. Each task declares concrete deliverables (rendered video, signed PDF, exported project). Agents are graded by **host-side verifiers** — integrity checks, project re-rendering, deterministic metrics, and multimodal judge calls — rather than by an LLM judge reading a transcript. The top single model + harness configuration (Claude Opus 5.6) averages 62.34/100; ~70.5% of zero scores come from failed gates or missing deliverables.

**Prereqs:** *(none — benchmark page)*
**Related:** [../agents/README.md](../agents/README.md) · [livecodebench.md](./livecodebench.md) · [humaneval.md](./humaneval.md)

---

## What it is

Agent benchmarks have been drifting toward LLM-judge-only pipelines, which mask deliverable-level failures — the agent writes a plausible-sounding report about what it "did" and the judge gives partial credit. OmniALE is a deliberate swing back toward the hard bar: *did the artifact actually render, compile, and match spec?*

The suite covers eight professional domains and is omni-modal by construction — tasks with only-text or only-vision inputs are out of scope. Agents operate in a unified GPU sandbox with 24 locally-hosted specialist models available to call, so orchestration choice is itself part of the evaluated skill.

## How it works

Each task has:
- **Declared deliverables** (files to produce, formats, expected structure).
- **Host-side verifiers**:
  - *Integrity gates* — files exist, parse, aren't empty.
  - *Re-rendering* — projects re-rendered to a reference viewport / audio stream.
  - *Deterministic metrics* — timing, counts, schema checks.
  - *Multimodal judge* — a frontier model compares the rendered artifact against a reference.
- **Stage-attributed failure tags** — perception → planning → execution → deliverable integrity, so error analysis can say *where* an agent broke.

## Why it matters

- Returns verifier-gated scoring to multimodal agent eval, at long-horizon scale.
- 17 model × harness configurations over three rounds reveals that the dominant bottleneck is still **perception/understanding** — agents fail to see or hear the task before reasoning can help.
- Provides a clean distribution for harness ablations: the same model can move ~8 points with a better harness (consistent with the harness-effect finding in CropChat, [arXiv:2611.02440](https://arxiv.org/abs/2611.02440)).

## Gotchas & tricks

- Verifier gates are strict: an agent that *almost* succeeds but produces a corrupted file gets 0. That is intentional, but skews "accuracy" distributions vs. soft-judge benchmarks.
- The 24 in-sandbox specialist models mean raw model strength is only part of the score — tool choice matters a lot.
- Judge-component of scoring is still a model call; results are reported with judge model held fixed.

## Sources

- Paper: *Omni Agents' Last Exam* — Wang et al., NJU-LINK Lab, 2026 — [arXiv:2612.48994](https://arxiv.org/abs/2612.48994)
