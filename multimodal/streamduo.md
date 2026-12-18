# StreamDuo
*Depth — on-policy self-distillation for streaming video understanding, with complementary History and Realtime teachers.*

**TL;DR:** Streaming video multimodal LLMs face a tradeoff: carrying visual history helps long-term recall but hurts real-time perception, so a "last few frames only" baseline matches complex memory models on streaming benchmarks. StreamDuo resolves this with on-policy self-distillation from *two* teachers — a **History teacher** fed compact captions of past events, and a **Realtime teacher** fed recent frames — routed per-step by evidence.

**Prereqs:** [README.md](README.md), [../post-training/_post-training.md](../post-training/_post-training.md)
**Related:** [causal-pdd.md](causal-pdd.md), [../post-training/reasoning/latent-reasoning.md](../post-training/reasoning/latent-reasoning.md)

---

## What it is

A training recipe for streaming video MLLMs — models that must answer questions about an unbounded video stream under a fixed memory budget. StreamDuo replaces the standard "memory-stack" architecture (ever-growing KV / token cache) with a distilled single-student model trained on-policy from two specialist teachers that each handle one side of the recall-vs-perception tradeoff.

## How it works

1. **Student rollouts.** The student processes the current frame window and emits a prediction for each query.
2. **History teacher.** Receives a *compact caption summary* of what happened earlier in the video (summaries are produced by a captioner on the same rollout). Good at questions that depend on past events ("what colour was the ball he threw two shots ago?").
3. **Realtime teacher.** Receives only the recent frames. Good at perceptual questions on current content.
4. **Evidence-based router.** Per-step, decide which teacher's distribution to match. The router uses signals like: does the question refer to past events? Is the current frame enough? A learned gate combines the signals.
5. **Distillation loss.** On the student's own rollouts (on-policy), distil from whichever teacher the router endorses.

Because both teachers see the student's actual trajectory, routing does not drift.

## Why it matters

- **Beats recent-frame baselines, memory-stack streaming models, and online video agents** on OVO-Bench and StreamingBench.
- Pattern is generalisable: any streaming task where "recent info" and "summarised past" trade off (audio, embodied, long-form game) can plug in the same two-teacher template.
- Argues against monolithic memory stacks: a cleaner separation between "what happened" and "what is happening" plus a router outperforms a growing cache.

## Gotchas & tricks

- The captioner is load-bearing — a weak history captioner makes the History teacher useless.
- The router must be *learned*, not hand-crafted; naive rules (question-word heuristics) under-perform.
- On-policy distillation matters — training the teachers on separate, off-policy data lets the student diverge from the teachers' operating regime and defeats the recipe.
- Fixed-memory budget assumption means long-tail questions about distant events still fail; StreamDuo improves the frontier, it does not remove it.
- Compose with KV-cache eviction for the Realtime teacher if real-time budget is tight.

## Sources

- Paper: *Harmonizing Past and Present: Streaming Video Understanding via Complementary On-Policy Self-Distillation* — Chen, Zhang, Qi, Zhang (PolyU-VCLab), 2026 — [arXiv:2612.26075](https://arxiv.org/abs/2612.26075)
