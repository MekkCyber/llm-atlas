# Case Study: LLaDA3.0-Live

*A 7.9B-total / 1.3B-active MoE "Thinker" plus a streaming audio "Talker" that together form the first open-source full-duplex speech-to-speech model to score above GPT-Realtime-2 on streaming synthesis. Headline technique: joint autoregressive + block-diffusion training in one backbone, enabling self-speculative decoding without a separate drafter.*

**Related concepts:** [self-speculative-decoding](../inference/self-speculative-decoding.md) · [_moe](../architectures/_moe.md) · [deepseek-moe](../architectures/deepseek-moe.md) · [aux-loss-free-balancing](../architectures/aux-loss-free-balancing.md) · [_rl](../post-training/_rl.md) · [rejection-sampling](../post-training/rejection-sampling.md) · [agents](../agents/README.md) · [multimodal](../multimodal/README.md)

*The "Thinker + Talker" dual-model pattern this case study describes is shared across three 2026 systems (LLaDA3.0-Live, Chronicle, OMNIVIA). A shared depth file for the pattern lives in a companion knowledge-graph update PR; this case study is deliberately narrow to the LLaDA3.0-Live system.*

---

## What this is

**LLaDA3.0-Live**, released December 2026 by Inclusion AI / AntAfu / Venus Team under Ant Group ([arXiv:2612.44721](https://arxiv.org/abs/2612.44721)). An open-weight, real-time full-duplex speech-to-speech foundation model built as a tandem:

- A 7.9B-parameter mixture-of-experts **Thinker** (1.3B active), which perceives audio, reasons, and emits text and control tokens.
- A streaming audio **Talker** that renders the Thinker's output as audio with ~10 ms first-frame latency and fine-grained control of prosody, emotion, dialect, and paralinguistics.

Everything — incoming audio, outgoing audio, text, and control signals — rides on **one causal timeline**, which is what makes correct interruption / backchannel / overlapping-speech handling possible. Long-horizon tool use (search, computer use) is **decoupled**: a background agent runs the slow work asynchronously and feeds results back into the Thinker on the same timeline.

The paper is the canonical reference for two ideas currently coalescing in the open voice-agent stack:

1. **Thinker + Talker tandem on a unified causal timeline** — three independent 2026 systems converge on this pattern (LLaDA3.0-Live, Chronicle, OMNIVIA).
2. **Joint autoregressive + block-diffusion training in one backbone**, enabling the backbone to serve as its own speculative drafter — a self-speculative-decoding recipe that eliminates the separate drafter model.

---

## Architecture at a glance

```
┌────────────────────────────┐
│ Streaming audio encoder    │   40 ms cadence, user-side audio → tokens
└────────────┬───────────────┘
             │
             ▼
┌────────────────────────────┐
│  Thinker (7.9B MoE)         │   consumes audio, text, and control
│    • AR objective           │   tokens on one causal timeline.
│    • Block-diffusion obj.   │   MoE: 1.3B active per token.
│    • Self-spec drafter      │   Delegates slow work to background agent.
└──────┬──────────────┬──────┘
       │              │
       │ Control      │ Text + prosody conditioning
       │ tokens       │
       ▼              ▼
┌──────────────┐  ┌────────────────────────────┐
│ Background   │  │ Talker (streaming decoder) │
│ agent worker │  │ • ~10 ms first-frame       │
│ (search, CU) │  │ • prosody / emotion /      │
└──────┬───────┘  │   dialect / paralinguistics │
       │          └──────────────┬─────────────┘
       │ Results on timeline      │
       └──────────────────────────► Output audio stream
```

**Thinker — MoE sizing.** 7.9B total parameters, 1.3B active per token. Standard MoE routing. The size choice balances coverage (knowledge, reasoning) with per-token latency; 1.3B active is roughly the budget needed to keep the Talker fed inside the first-frame latency envelope.

**One causal timeline.** Every event — incoming audio frame, generated text token, emitted audio frame, delegation trigger, search-result ingestion — has an index on a single sequence. The Thinker attends across all of it. This lets the model "notice" that the user has started speaking mid-generation and pivot on the next token.

**Decoupled delegation.** When a response needs a search result or a computer-use action, the Thinker emits a delegation token and continues the dialogue. A background executor runs the task and inserts its result back onto the timeline. The Thinker reads the result the way it reads any other input and integrates it into the next turn — no freezing of the dialogue.

---

## Training recipe

### Stage 1 — Joint AR + block-diffusion pretraining

The Thinker is trained in a shared backbone with two objectives:

- **Autoregressive next-token prediction** — standard LM loss on text, audio-token, and control-token streams.
- **Block-diffusion** — predict a short span of tokens by denoising. The paper refers to this as a "block diffusion objective"; mechanically it's a masked / corrupted-span prediction with multiple denoising steps over short windows.

The two objectives share **the same parameters** — not a joint encoder with two heads, but one backbone optimized for both. This is what later enables self-speculative decoding.

Audio and multimodal pretraining data are mixed with text pretraining. Specific proportions aren't in the public abstract.

### Stage 2 — SFT

Standard supervised fine-tuning on dialogue traces with annotated interruption / backchannel behavior and tool-use trajectories. Both audio-in / text-out and audio-in / audio-out pairs are used.

### Stage 3 — RL

Online RL in a live sandbox: simulated users interact with the agent, reward signals come from interaction-quality scores (latency-aware success, interruption-handling correctness, natural backchannel placement). GRPO-style group-relative advantages; verifiable sub-rewards where possible.

The RL stage shapes the Talker's interruption / resumption timing and the Thinker's delegation decisions. It is also where the agentic behavior (search, computer use) gets tuned under end-to-end task reward.

---

## Self-speculative decoding

The headline inference-time innovation.

Standard speculative decoding needs a separate small drafter model. LLaDA3.0-Live's Thinker drafts *itself*:

1. The block-diffusion head produces a short span of candidate tokens in one forward pass (parallel, since diffusion denoises a window at once).
2. The autoregressive head verifies the candidates in one more forward pass.
3. Accepted tokens are committed; rejected tokens fall back to standard AR.

Because both heads live in the same weights, no separate drafter infrastructure is required. See [self-speculative-decoding](../inference/self-speculative-decoding.md) for the mechanism.

---

## Key results

| Benchmark | LLaDA3.0-Live | Notes |
| --- | --- | --- |
| Artificial Analysis Intelligence Index — **Conversational Dynamics** | **94.3** | 600 ms interruption, 990 ms resumption latency |
| **Full-Duplex-Bench v3** | **53** | first open-source model at this bar |
| Streaming speech synthesis quality | **> GPT-Realtime-2** | Talker-level evaluation |
| Talker first-frame latency | **10 ms** | |

The headline: the first open-source release that matches or beats closed frontier real-time voice systems on the dynamics-sensitive benchmarks, with a clean path to deployment via MoE sparsity and self-speculative decoding.

---

## What this unblocks

- **Open-source voice agent stack.** Previously the production-grade full-duplex voice stack was closed (GPT-Realtime, Gemini Live). LLaDA3.0-Live is the first open artifact at that bar.
- **Thinker + Talker as a pattern.** Chronicle and OMNIVIA converge on the same tandem architecture; LLaDA3.0-Live is the largest-and-strongest instance and sets the capability ceiling.
- **Self-spec from a single backbone.** Eliminates the operational cost of running a separate drafter. Likely to propagate to text-only LLMs where block-diffusion-style denoising can be grafted onto the existing AR objective.
- **Decoupled delegation.** Establishes the "foreground conversation + background agent" pattern as a first-class architectural concept, not an afterthought.

## Related concepts

- Self-speculative decoding mechanism — [self-speculative-decoding](../inference/self-speculative-decoding.md)
- Full-duplex architecture pattern — covered in the companion KG-update PR under `multimodal/full-duplex-voice.md`
- MoE background — [_moe](../architectures/_moe.md) · [deepseek-moe](../architectures/deepseek-moe.md) · [aux-loss-free-balancing](../architectures/aux-loss-free-balancing.md)
- RL for interaction behavior — [_rl](../post-training/_rl.md)
- Rejection-sampling SFT (used in stage 2 data synthesis) — [rejection-sampling](../post-training/rejection-sampling.md)
- Agents / tool use / computer use — [agents](../agents/README.md)
