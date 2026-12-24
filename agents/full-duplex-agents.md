# Full-Duplex Agents
*Depth — agents whose perception and action run concurrently rather than in strict turn-by-turn order.*

**TL;DR:** Most computer-use and voice agents assume a strict loop: perceive → think → act → wait for next observation. **Full-duplex agents** decouple perception from action so screen events, speech input, and model actions can all be in flight at the same time. Required for real-time voice / streaming / interrupt-driven interaction.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [reflective-fine-tuning](reflective-fine-tuning.md)

---

## What it is

Turn-based agents are *half-duplex*: they commit the model's attention to one phase at a time. This is fine for text-only chat, where the user clearly takes turns with the model. It breaks for:

- **Voice assistants** that must listen while speaking (and interrupt when the user does).
- **Computer-use agents** that should react to notifications or UI changes mid-task.
- **Streaming tool outputs** where the model must decide to interrupt a long-running tool call.

A **full-duplex agent** architecturally decouples the perception channel (audio-visual input, screen events) from the action channel (keyboard/mouse, speech output, tool calls). Both channels tick independently; the model routes between them.

MiniSkydive (2026) is a representative open-source instance, built as a training-free harness around existing VLMs.

## How it works

Three structural moves recur across full-duplex agent designs:

**1. Decoupled perception / action streams.**
Perception is a continuous ingest process: screen captures, VAD segments, speech transcripts flow into a shared *event bus* with timestamps. Action is a separate process: the model emits typed events (speech tokens, pointer events, tool calls) tagged with when they should fire. The streams do not block each other.

**2. Dual-speed reasoning sharing context.**
- **System 1 (fast):** a short-horizon responder that handles reflexive outputs — acknowledgements, small mouse moves, partial speech. Budgeted at O(100 ms).
- **System 2 (slow):** a planner that owns longer-horizon goals (which app to open next, what to say when the long tool call returns). Runs at human-noticeable intervals.
- Crucially, both read and write a **shared context** — one chronologically-ordered scratchpad. System 1 can rely on System 2's recent conclusions without an explicit handoff.

**3. Rolling context + on-demand recall.**
A compact rolling window (say, last N events) keeps prompt length bounded. When the planner needs older events — "what was on the screen five minutes ago?" — it issues a recall query that pulls raw history from an append-only store. Avoids the cost of carrying everything inline while preserving full retrospectivity.

## Why it matters

- **Voice is the pressure.** Half-duplex voice agents interrupt and get interrupted awkwardly; full-duplex is the path to natural real-time conversation.
- **Error recovery.** A full-duplex agent can notice a UI change mid-action and abort, where a turn-based one is blind until it finishes its action.
- **Benchmarkable.** Dedicated benchmarks (OSWorld-Verified real-time, Skydive-Arena, OmniInteract) separate full-duplex competence from static-step accuracy.
- **Composes with existing VLMs.** The 2026 open-source result is *training-free* — the architecture sits on top of a frozen VLM. This lowers the bar for adoption.

## Gotchas & tricks

- **Event-bus ordering is load-bearing.** Out-of-order or stale events break the planner's world model. Use monotonic timestamps and explicit event IDs.
- **System 1 must not drift.** Fast responder outputs can accumulate error (e.g. repeatedly re-acknowledging). Periodic reset via System 2 is a common fix.
- **KV cache invalidation.** Any time the shared context is edited (compression, recall insertion), KV caches must be reset for the affected prefix. Naive implementations throw away cache on every new perception event; smarter ones pin the prefix and only invalidate the suffix.
- **Latency vs. interrupt granularity.** Interrupt windows shorter than one System-1 step aren't meaningful. Choose System-1 step length based on your interrupt-response spec.
- **Still turn-based under the hood.** The underlying VLM is called sequentially; full-duplex is an *architecture* of streams around a sequential core. True parallel inference is a separate optimization.

## Sources

- Paper: *MiniSkydive: Exploring Open-Source Full-Duplex Agents for Real-Time Computer Use and Interaction* — MiG Team, 2026 — [arXiv:2612.35593](https://arxiv.org/abs/2612.35593)
- Related: *Moshi: a speech-text foundation model for real-time dialogue* — Défossez et al., 2024 — early full-duplex voice architecture.
