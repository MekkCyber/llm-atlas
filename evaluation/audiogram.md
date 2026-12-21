# AudioGram
*Depth — benchmark asking whether text-only LLMs can read and write audio by treating numerical spectrograms as text and emitting Python synthesizers.*

**TL;DR:** 618 cases, 12 tasks, three domains (speech, general audio, music). Text-only frontier LLMs read spectrograms serialized as numerical text and write Python programs that synthesize sound — no audio tokenizer, no fine-tuning. Across 23 frontier models, GPT-6.3 Astra ranks first in both generation and understanding. Models do better at speech *synthesis* than speech *transcription*; the pattern reverses in music. LLMs capture acoustic structure but struggle with semantic content.

**Prereqs:** *(none)*
**Related:** [../multimodal/README.md](../multimodal/README.md) · [mmlu.md](mmlu.md) · [ifeval.md](ifeval.md)

---

## What it is

A cross-domain *auditory check-up* for text LLMs, introduced by Wang, Ji, Zhou, Lei, Zhao (Zhejiang University, 2026). Skips audio encoders entirely: spectrograms are rendered as numerical tables, LLMs read them as text, and generate audio by emitting Python programs rather than audio tokens.

- **Cases.** 618 individual items across the 12 tasks.
- **Tasks.** Spread across speech (transcription, synthesis, speaker tasks), general audio (classification, description, generation), and music (MIR tasks, synthesis).
- **No training signal.** All evaluated LLMs are prompted zero-shot; none are audio-adapted.
- **Program-aided audio.** For generation tasks, the LLM's output is a Python program that is executed to produce the audio; the audio is then scored.

## How it works as an LLM eval

- **Input.** Either a numerical spectrogram (for understanding tasks) or a natural-language audio description (for generation tasks).
- **Output.** For understanding, a direct answer (label, transcription, description). For generation, a Python program whose execution produces the audio file.
- **Grading.**
  - **Understanding.** Task-specific metrics — WER for transcription, accuracy for classification, BLEU/semantic overlap for description.
  - **Generation.** Perceptual metrics on the synthesized audio plus text-grounded correctness checks.
- **Composite.** Weighted combination across the 12 tasks per domain.

## Why it matters

- **A surprising capability.** Non-trivial audio understanding and generation from pure text LLMs without an audio adapter.
- **Clean acoustic/semantic split.** Models handle acoustic structure (envelope, harmonic content) reasonably well; they drop on semantic recovery (words from speech spectrograms).
- **Decision support for multimodal stacks.** Teams building audio LMs get a concrete signal on when a dedicated encoder is required vs when program-aided audio suffices.
- **Reproducibility.** Program-aided generation produces an auditable artifact (the Python script), which eases debugging and comparison.

## Gotchas & tricks

- **Spectrogram serialization format matters.** Different numerical renderings (log-mel, STFT magnitude, per-octave CQT) give different results; the benchmark fixes a format, but transfer to other formats is non-trivial.
- **Program execution is a confound.** A model that emits broken Python scores zero on a task whose grader needs an audio artifact. Separate code-correctness and audio-quality subscores when debugging.
- **Music > speech on transcription.** The task-level inversion suggests that *structured periodicity* is easier for text LLMs than *discrete phonetic content*; keep this in mind when generalizing.
- **23-model sweep is dated quickly.** Model rankings move; use the benchmark design more than the ranking snapshot.

## Sources

- Paper: *Can Text-LLMs Directly Read and Write Audio? A Cross-Domain Auditory Check-up for Frontier Models* — Wang, Ji, Zhou, Lei, Zhao, Zhejiang University, 2026, [arXiv 2612.22854](https://arxiv.org/abs/2612.22854). AudioGram benchmark, 618 cases, 12 tasks, 23 models.
