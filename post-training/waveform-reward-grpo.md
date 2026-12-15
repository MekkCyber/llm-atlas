# Waveform-Reward GRPO

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A GRPO variant for Large Audio Language Models (LALMs) that **distills a frozen specialist TTS teacher** into the student by scoring the student's generated waveform. The teacher's log-likelihood over the student waveform is the **acoustic reward**; semantic rewards (content faithfulness) and speech-quality constraints are added; the whole mixture is optimized by standard GRPO. Reported gains: +8.4% / +9.1% VStyle Overall on Fun-Audio-Chat-8B and StepAudio2-mini.

**Prereqs:** [grpo](grpo.md), [_rl](_rl.md), [_rewards](_rewards.md)
**Related:** [rlvr](rlvr.md), [rejection-sampling](rejection-sampling.md)

---

## What it is

LALMs generate speech tokens that a vocoder renders to waveforms. They tend to lag behind specialist TTS systems on expressiveness: prosody, emotion, and voice-style control. The usual distillation recipes (feature-matching, token-level KD) require the teacher and student to share a latent space — which typical LALM-vs-TTS pairs do not.

Waveform-Reward GRPO uses the **waveform itself as the shared interface**: the teacher TTS scores the likelihood of the student's generated waveform, and that score becomes the reward in a GRPO loop. The teacher stays frozen; nothing is required of the teacher except a per-waveform likelihood or quality score.

## How it works

Per GRPO step, for prompt $q$:

1. Sample $G$ candidate speech outputs from the student LALM; decode each to a waveform $w_i$.
2. Compute the **acoustic reward** $r^{\text{ac}}_i = \log p_{\text{TTS-teacher}}(w_i \mid q)$.
3. Compute auxiliary rewards: content faithfulness via a speech recognizer (ASR) + text matching; length and prosody constraints; a speech-quality model.
4. Combine: $r_i = \alpha \, r^{\text{ac}}_i + \beta \, r^{\text{content}}_i + \gamma \, r^{\text{quality}}_i$.
5. Apply the standard [GRPO](grpo.md) update: group-mean-normalized advantages, PPO-clipped ratio, KL to the reference LALM.

The structure is the standard GRPO skeleton; the novelty is the reward class.

## Why it matters

- Clean, principled recipe for distilling a **non-text specialist** into an LLM without a shared latent space. The pattern generalizes to video / 3D / music distillation where the teacher ≠ the student's representation.
- Keeps GRPO's advantages: no value network, standard infra, works from a reasonable SFT checkpoint.
- Decouples "how good does it sound" (frozen teacher) from "how trainable is the student" (LALM optimized by RL).
- Reported deltas (+8.4–9.1% VStyle Overall, +4.4–5.6% EchoMind VES) are large for post-training on open LALM baselines.

## Gotchas & tricks

- The teacher TTS must be robust to out-of-distribution student waveforms early in training — the first rollouts sound like static. A "quality floor" constraint prevents the reward from giving credit for degenerate audio that happens to score high.
- Reward weights ($\alpha, \beta, \gamma$) are not uniform across stages. Acoustic reward dominates late in training; semantic reward keeps the student from reward-hacking into fluent-sounding gibberish.
- Vocoder choice matters: if the student and the teacher evaluator share a vocoder, the acoustic reward is inflated. The paper uses a separate vocoder for eval scoring.
- Group size: larger $G$ (16+) stabilizes the acoustic reward because waveform likelihood is noisy.

## Sources

- Paper: *WaveRL: Reinforcement Learning for Expressive Speech Distillation in Large Audio Language Models* — Tianle Liang, Chong Deng, Yifu Chen, et al. — Zhejiang U., Token Foundry / Alibaba — arXiv:2612.18324.
- Background: *DeepSeekMath* — Shao et al., 2024 — GRPO.
