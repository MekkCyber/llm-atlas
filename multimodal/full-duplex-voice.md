# Full-Duplex Voice (Thinker / Talker Architecture)

*Depth — the dual-model pattern for real-time speech-to-speech agents.*

**TL;DR:** Full-duplex voice agents listen and speak *simultaneously* on one causal timeline, like a human on a phone call. The dominant open-source pattern (LLaDA3.0-Live, Chronicle, OMNIVIA, 2026) is a **tandem**: a large *Thinker* language model that handles perception, reasoning, and delegation, coupled with a small streaming *Talker* decoder that produces audio with ~10 ms first-frame latency. Dialogue, interruption, and backchannel behavior are shaped by RL on live sandbox interactions. Long-horizon tool use (search, computer use) is *decoupled* from the dialogue timeline — background execution feeds the Thinker asynchronously while the Talker keeps the conversation responsive.

**Prereqs:** [README.md](README.md), [../post-training/_rl.md](../post-training/_rl.md)
**Related:** [../agents/README.md](../agents/README.md) · [../inference/README.md](../inference/README.md) · [../architectures/_moe.md](../architectures/_moe.md)

---

## What it is

A system architecture for real-time speech-to-speech agents that handles three things that a half-duplex (take-turns) voice assistant cannot:

- **Interruption.** User interrupts mid-sentence; the model stops mid-token and pivots.
- **Backchannels.** "Mm-hm," "yeah," "right" emitted while the user is still speaking.
- **Overlapping speech.** Model speaks while actively listening to the user's next phrase.

The canonical architecture:

1. **Streaming audio encoder.** Converts incoming audio to tokens or embeddings on a fixed cadence (e.g., every 40 ms).
2. **Thinker.** A language model (typically MoE for parameter efficiency) that consumes encoded audio, text, and internal state on one *causal timeline*. Emits text tokens, control tokens (for delegation, interruption handling), and conditioning for the Talker.
3. **Talker.** A streaming audio decoder (1–3B parameters) that produces output audio frames with low first-frame latency and fine-grained prosodic control (emotion, dialect, paralinguistics).
4. **Decoupled background execution.** For slow operations (web search, tool calls, computer use), a parallel worker runs *asynchronously*; results are fed back to the Thinker, which decides how to integrate them into the dialogue.

All four components share one causal timeline — every event (incoming audio frame, generated text token, emitted audio frame) has an index on it. This is the key design choice that enables correct pause / backchannel / interruption handling.

## How it works

### The causal timeline

Standard LLM inference has one token per step. Full-duplex has multiple event streams:

- Incoming audio tokens (from user speech encoder).
- Outgoing audio tokens (from Talker).
- Text tokens (Thinker's internal reasoning / response).
- Control tokens (interruption signals, delegation triggers).

All streams are serialized into one causal sequence with explicit positional markers. The Thinker sees everything in time order and attends across streams. This is what makes it possible to interrupt a model mid-token: the next incoming audio-token is part of the same sequence, and the model's next action is conditioned on it.

### Training stages

1. **Pretraining.** Audio+text LM pretraining on large speech corpora.
2. **SFT.** Supervised fine-tuning on dialogue traces with interruption / backchannel annotations.
3. **RL.** Online RL in a live sandbox: simulated users interact with the agent, reward signals come from interaction-quality scores (correct interruption handling, natural pauses, latency-aware resumption).

Chronicle and OMNIVIA use variants of this stack; LLaDA3.0-Live adds a joint autoregressive + block-diffusion objective to the Thinker for self-speculative decoding (no separate drafter).

### Decoupled delegation

The Thinker's foreground loop is latency-bounded: it must emit the next token within a hard deadline to keep the Talker fed. For tasks that take longer (a web search, computer-use agent trajectory), the Thinker emits a *delegation token* and continues the dialogue. A background executor runs the slow task; when it returns, the Thinker reads the result on the timeline like any other input and integrates it into the next turn.

### Latency targets

- First-frame audio output: **~10 ms** (Talker).
- Interruption response: **~600 ms** (user interrupts to end of model silence).
- Resumption (model picks back up after acknowledging interrupt): **~990 ms**.

These are the LLaDA3.0-Live numbers; OMNIVIA reports comparable targets on consumer hardware (single RTX 3080 with INT8 quantization).

## Why it matters

- **Changes what "voice agent" means.** Half-duplex voice assistants are closer to a dial-in interface. Full-duplex is closer to a phone call, with all the expectations that brings.
- **Unifies three architectures.** LLaDA3.0-Live, Chronicle, and OMNIVIA independently arrive at the Thinker + Talker + decoupled-delegation pattern. It is becoming the open-source default.
- **Enables agentic voice.** Decoupled delegation is what lets a voice agent do real tool-use (search, browse, operate a computer) without freezing the dialogue. This is the architectural prerequisite for voice-based long-horizon agents.
- **RL-tuned interaction behavior.** Interruption, pausing, and backchannels are learned via live-sandbox RL, not hand-coded with silence detectors — which is why the behavior sounds natural and generalizes across topics.

## Gotchas & tricks

- **One causal timeline is non-negotiable.** Treating audio and text as separate conversations (with sync-only-at-turns) loses the mid-token interruption capability. The timeline unification is the whole point.
- **Talker size matters a lot.** Below ~1B the audio quality / prosody control drops sharply; above ~3B the latency budget becomes hard to hit on consumer hardware. 1–3B is the current sweet spot.
- **MoE Thinker helps.** The Thinker needs to be large for coverage (knowledge, reasoning) but low-active-params for latency. MoE is a natural fit (LLaDA3.0-Live: 7.9B total / 1.3B active).
- **Benchmarks are young.** Full-Duplex-Bench v2/v3, Artificial Analysis Conversational Dynamics, WavAgentBench — all 2025–2026 benchmarks. Results from before this benchmark line are not comparable.
- **Quantization + consumer hardware.** OMNIVIA's INT8 quantization + 3B Talker runs on a single RTX 3080. Target hardware shapes the Talker size choice as much as quality.

## Sources

- Paper: *LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex* — Ant Group / Inclusion AI, 2026 — [arXiv:2612.44721](https://arxiv.org/abs/2612.44721)
- Paper: *Chronicle: Unified Data, Post-Training, and Evaluation Framework for Real-Time Dual-Brain Voice Agents* — Chen et al., 2026 — [arXiv:2612.41890](https://arxiv.org/abs/2612.41890)
- Paper: *OMNIVIA Technical Report* — Wave R&D Team, 2026 — [arXiv:2612.45296](https://arxiv.org/abs/2612.45296)
- Benchmarks: Full-Duplex-Bench v3, Artificial Analysis Intelligence Index (Conversational Dynamics), WavAgentBench.
