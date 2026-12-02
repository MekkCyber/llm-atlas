# Proactive Streaming Scaffold
*Depth — training-free protocol around a VLM that turns it into a proactive streaming assistant.*

**TL;DR:** Off-the-shelf VLMs can give strong task-relevant answers but can't pace themselves over time — they repeat, ignore prior responses, and misjudge task progress. LiveCue shows that a *training-free* scaffold with three control loops (intent-based protocol selection, task-state tracking, delivered-response ledger) is enough to make a vanilla VLM outperform streaming-trained models and agent frameworks on proactive-streaming benchmarks across three Qwen backbones. Gains grow with backbone size — the scaffold is unlocking latent capability, not adding new skills.

**Prereqs:** [../multimodal/README.md](../multimodal/README.md)
**Related:** [../fundamentals/attention.md](../fundamentals/attention.md)

---

## What it is

A control stack wrapped around a frozen VLM for streaming video understanding. The VLM is unchanged; what's new is the *protocol* the stack imposes on its usage:

1. **Protocol selection.** Infer user intent at session start (watch for an event? narrate? alert on anomalies?) and pick an interaction protocol — how often to speak, what to speak about, when to stay silent.
2. **Task-state tracker.** A running summary of task progress across frames. Updated per frame or per salient event, injected into the VLM prompt.
3. **Delivered-response ledger.** A record of what the assistant has already said. Used to suppress repetition and to pace new outputs — if the ledger shows the user was told about event X 2 seconds ago, don't say it again.

## How it works

```
frames_t ──▶ VLM: perception call        (fast, local)
                     │
                     ▼
         update task-state tracker
                     │
                     ▼
         consult protocol + ledger: should assistant speak now?
                     │  yes
                     ▼
         VLM: generate response | state, ledger, protocol
                     │
                     ▼
         append to delivered-response ledger
```

Everything is prompt / state scaffolding — no finetuning, no new weights. The VLM's own capabilities drive quality; the scaffold enforces behavioral regularity over time.

## Why it matters

Streaming VLM benchmarks have been dominated by streaming-trained models. LiveCue's win says the problem is not primarily a model-capability problem, it's a *protocol* problem. That reframes the deployment path: you can bolt proactive streaming onto any sufficiently strong VLM without a training run, and benefit from future VLM improvements automatically. Cheaper, more portable, and distinguishes capability from scaffold in a benchmark domain where they've been conflated.

## Gotchas & tricks

- The protocol inference step is a one-shot classification prompt — but it's load-bearing. Mis-identify intent and the ledger never applies the right suppression rule.
- Scales with backbone: weak backbones can't follow complex ledger instructions reliably, so the scaffold is most effective on models already capable of long-context instruction following.
- Latency budget: three inference passes per frame is a lot; batching or skipping the state-update call on quiet frames is standard.

## Sources

- Paper: LiveCue: Your VLM Is Secretly a Proactive Streaming Assistant — Zeng, Zhu, Zhang et al. — arXiv:2611.40933 — [AlphaXiv](https://www.alphaxiv.org/abs/2611.40933)
