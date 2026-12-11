# CausalViT
*Depth — a native-causal hybrid vision encoder for million-token visual contexts.*

**TL;DR:** A vision encoder designed to be dropped in front of an LLM at million-token visual contexts without blowing up memory or losing spatial detail. CausalViT uses a **3:1 hybrid**: every fourth block runs *causal* attention across frames while the other three stay *bidirectional within a frame*. A learned **PatchSelector** prunes 60–75% of visual tokens. Delivers 2.23× LLM prefill speedup at 256K visual context.

**Prereqs:** [attention](../fundamentals/attention.md), [mla](../architectures/mla.md)
**Related:** [refmem](../inference/refmem.md)

---

## What it is

A visual frontend for VLMs that is itself **streaming-compatible**. Standard ViTs are fully bidirectional across all visual tokens, which is quadratic in sequence length and blocks any notion of "past" vs. "future" frames. CausalViT keeps the strong per-frame bidirectional structure (needed for fine spatial semantics) but introduces causality *across* frames so history memory is constant.

## How it works

- **3:1 block schedule.** In each group of four transformer blocks, three use full bidirectional attention restricted to tokens of a single frame; the fourth uses causal attention across all frames up to the current one. The intra-frame blocks preserve spatial detail; the causal block aggregates temporal context.
- **PatchSelector.** A learned token-pruning module scores each visual patch and drops 60–75%, keeping the rest for the downstream LLM. Scoring is content-dependent — redundant background patches drop, informative ones stay.
- **Two-stage pretraining.** Stage 1 trains the encoder on image + short video to establish the mixed-attention backbone; stage 2 extends to long-video supervision so the causal blocks and PatchSelector learn to operate at high token counts.
- At inference, the causal structure matches the downstream LLM's own autoregressive pattern, so prefill parallelizes well.

## Why it matters

- Visual context has been the long-pole for VLMs — a 1-hour video blows up any dense bidirectional encoder.
- Making the **encoder itself** streaming-friendly (not just the LLM) is the obvious next move.
- Reported: **2.23× LLM prefill speedup at 256K visual context**; scales to millions of tokens under bounded KV memory; matches or exceeds comparable encoders on image + long-video benchmarks.

## Gotchas & tricks

- Pure causal across frames would destroy temporal context for tasks that need to look backward and forward (e.g. action recognition) — the intra-frame bidirectional blocks are load-bearing.
- PatchSelector training is coupled to the encoder; swapping encoders breaks the pruning calibration.
- At very long contexts, the 3:1 ratio starts to over-prune; the paper's two-stage recipe addresses this but hyperparameters are context-length dependent.

## Sources

- Paper: *CausalViT: A Native Causal Vision Encoder at Million-Token Scale* — Diao et al. (KlingAI), 2026 — [arXiv:2612.11463](https://arxiv.org/abs/2612.11463)
