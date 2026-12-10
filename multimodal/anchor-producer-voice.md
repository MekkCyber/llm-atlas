# Anchor-Producer Full-Duplex Voice Architecture

*Depth — a single transformer that speaks and reasons concurrently by splitting roles, with a commit-late policy gating the speaker.*

**TL;DR:** Full-duplex voice models must reply quickly, but hard questions need time to reason — speaking before thinking produces confident hallucinations. The anchor-producer design runs two coupled roles on one backbone: the **anchor** streams audio tokens in real time to maintain turn-taking fluency, while the **producer** does latent chain-of-thought on the shared KV cache. A **commit-late policy** gates the anchor: verdicts, numbers, and final answers stay as placeholders in the spoken stream until the producer's reasoning settles, at which point the anchor smoothly fills them in.

**Prereqs:** [../multimodal/README.md](../multimodal/README.md), [../post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md)
**Related:** [../post-training/reasoning/long2short.md](../post-training/reasoning/long2short.md)

---

## What it is

A full-duplex voice model has to handle three things at once: detect when the user stops speaking, decide what to say back, and produce streaming speech output — all with latency low enough to feel natural (<300ms response onset). Two existing approaches both fail:

- **Reason first, then speak.** Low hallucination, but the model stalls for seconds on hard prompts — unnatural.
- **Speak immediately, no reasoning.** Natural cadence, but produces fluent-sounding wrong answers (Big Bench Audio: 83.1% in the paper's ablation).

Anchor-producer is a third path: *both* at once on a single backbone, with a specific gate that prevents the speaker from locking in content the reasoner hasn't confirmed.

Named after live-television production: a news anchor keeps talking fluently while an executive producer in the earpiece works out the facts and feeds them in when ready.

## How it works

### The two roles, one model

A single transformer runs full-duplex with two concurrent token streams:

```
anchor stream (audio out):  t1 t2 t3 ___ t5 t6 ___ ___ t9 ...
producer stream (latent):   r1 r2 r3 r4 r5 r6 r7 r8 r9 ...
```

- **Anchor tokens** are audio output — the speech the user hears. Emitted at a fixed rate to maintain conversational cadence.
- **Producer tokens** are latent reasoning tokens on the same sequence — not spoken, used only for internal computation. Emitted as fast as compute allows.
- Both share the KV cache; the producer's reasoning conditions the anchor's next audio emission without going through a separate model.

### The commit-late policy

The anchor cannot say anything the producer hasn't confirmed. Operationally:

1. **Classification.** The anchor's next token is classified into **commit-sensitive** (numbers, verdicts, named entities, final answers) vs **commit-safe** (filler, acknowledgments, structural phrasing).
2. **Gate.** Commit-sensitive tokens are gated on a producer-provided signal — a boolean *ready* flag that the producer emits when its latent reasoning has stabilized on the value.
3. **Placeholder emission.** While *ready = False*, the anchor emits commit-safe audio — natural-sounding fillers, scaffolding, continuation phrases — in place of the pending commit-sensitive token.
4. **Backfill.** When *ready* flips, the anchor smoothly inserts the confirmed value into the audio stream, acoustically consistent with the surrounding filler.

The structure is enforced at training time: the model is trained on data where commit-sensitive content is held until a `<ready>` marker, so the policy is a learned behavior, not a hand-coded wrapper.

### Training

- Single 27B backbone with audio in/out and latent reasoning capability.
- Trained with supervised data on paired (query, latent reasoning trace, anchor-with-placeholders audio) triples.
- Commit-late policy is instantiated purely by the training data distribution — the released model emits placeholders and backfills without a separate control mechanism.

## Why it matters

- **Decouples latency from capability.** The anchor runs at conversational speed regardless of problem difficulty; the producer takes as long as it needs. Both share compute on one pass.
- **Measured gain, same weights.** Big Bench Audio: **83.1% → 97.6%** by activating commit-late on the same model. Isolates the architectural win from any training-data change.
- **Pattern generalizes.** The commit-late split is applicable to any streaming generation where fluency and correctness trade off — subtitling, live translation, dictation with autocorrect, real-time code completion with reasoning.
- **Single-model, single-cache.** No separate "reasoner" and "speaker" models to keep in sync; the shared KV cache is the coordination primitive.

## Gotchas & tricks

- **Commit-sensitive classification must be high-recall.** Missing a commit-sensitive token (treating a number as filler) erases the entire gain for that answer — a single wrong digit passes the gate.
- **Placeholder content needs acoustic consistency.** Filler audio that doesn't blend into the backfill is jarring; the model is trained on data where this blending is demonstrated.
- **Producer may never commit.** On unanswerable or hallucination-prone prompts, the *ready* flag can stay False indefinitely. The anchor needs a fallback behavior (acknowledge uncertainty, ask a clarifying question, hand off to text) — the paper trains this explicitly.
- **Not a universal fix for audio hallucinations.** Factually-false commit-safe content (e.g., confident wrong background claims that aren't numbers) still leaks. The gate catches a specific class.
- **Latency pressure caps producer depth.** Under tight response windows the producer can't do arbitrarily long reasoning; the gain is bounded by how much reasoning fits in the time between user utterance and the first commit-sensitive anchor token.

## Sources

- Paper: *Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model (Sophon-Realtime v2 Technical Report)* — Ma, Yin, Chen, Song, Zhang, Yang, Yao (Adventists AI / Zhejiang Univ. / U. Virginia / U. Sydney) — 2026 — [arXiv:2612.12517](https://arxiv.org/abs/2612.12517).
