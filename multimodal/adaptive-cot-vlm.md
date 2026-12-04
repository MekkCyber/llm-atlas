# Adaptive CoT for VLMs (Pilot/Jet Routing)
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A training-free inference-time scheme that lets a single frozen VLM alternate between a fast "Pilot" mode and a slow "Jet" mode. Pilot makes non-generative decisions by reading the first-token output logits (continue reasoning? which image to show?) and Jet does the actual generation. They share weights and KV cache, so overhead is minimal. Matches full CoT accuracy with substantial latency reductions across 10 image/video reasoning benchmarks.

**Prereqs:** [../post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md), [../post-training/reasoning/length-penalty.md](../post-training/reasoning/length-penalty.md)
**Related:** [_unified-multimodal-models.md](./_unified-multimodal-models.md) · [../post-training/reasoning/long2short.md](../post-training/reasoning/long2short.md)

---

## What it is

CoT-trained VLMs reason over long traces, which dominates inference latency on image and video reasoning tasks. Existing "adaptive reasoning" work fixes this by *training* a lightweight controller to decide when to stop or branch. **Adaptive CoT for VLMs (JeVLM)** removes the controller: the same frozen model acts as its own controller, reading its first-token distribution instead of generating anything.

Two modes on the same weights and cache:
- **Pilot** — the model is prompted with a control question ("should I continue reasoning? which image should I attend to?"). It does *not* generate tokens; it just produces first-token logits, which become the controller's decision.
- **Jet** — the model either continues the CoT segment or produces the final answer, depending on Pilot's decision.

## How it works

```
loop:
    pilot_logits = model.forward(prompt + partial_trace + pilot_question)[0]
    decision     = argmax over {continue, answer, switch_image}
    if decision == answer: break
    jet_output   = model.generate(prompt + partial_trace + mode_token=jet)
    partial_trace.append(jet_output)
```

Key efficiency moves:
- **Weight sharing** — Pilot and Jet are the same model.
- **KV cache reuse** — the shared cache up to `partial_trace` is reused across modes; only the appended tokens require new compute.
- **Non-generative pilot** — reading logits is a single forward pass, no token sampling, no beam search.

Variants trade accuracy for latency by changing the pilot question (coarser → fewer Jet segments) and the max number of pilot-jet alternations.

## Why it matters

Three concrete wins:
1. **Zero training cost** — works on any CoT-trained VLM out of the box.
2. **Latency / accuracy Pareto** — beats or matches full CoT at a fraction of output length. The paper reports a 70.74 total-average across 10 benchmarks on Qwen3.8-27B for the accuracy-oriented variant.
3. **Adaptive image attention** — Pilot can decide *which* image to show next, so multi-image tasks see a mid-reasoning image switch without the usual re-encoding cost.

## Gotchas & tricks

- **Pilot question matters** — a vague question ("done?") degrades decisions. The paper's question templates are specific and benchmark-aligned.
- **First-token logit noise** — some VLMs' first token is a BOS-like pad; strip it before reading logits.
- **Cache coherence** — if Pilot and Jet use different system prompts, the shared cache must *not* include the differing prefix segment. Easiest: identical prefix, differing only after a mode token.
- **Not a controller-model substitute everywhere** — works best when the base model is already CoT-trained; cold models' first-token logits are not a reliable controller.
- **Compose with [length-penalty](../post-training/reasoning/length-penalty.md)** at training time for the best latency-accuracy curve.

## Sources

- Paper: *JeVLM: System 1.5 Made Easy for VLMs* — 2026 — [arXiv:2612.04177](https://arxiv.org/abs/2612.04177).
