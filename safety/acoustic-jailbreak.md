# Acoustic Jailbreaks

*Depth — adversarial audio perturbations against audio-language models, and how behavioral-loss attacks (Cloak) survive test-time defenses.*

**TL;DR:** Audio-language models (ALMs) accept raw audio as input, which gives attackers a new perturbation surface. Classical acoustic jailbreaks optimize a waveform or spectrogram perturbation to trigger harmful completions; these work on undefended ALMs but mostly collapse under test-time defenses (input sanitization, hidden-state probing, response filtering). **Cloak** adds a behavioral loss — a term that pushes hidden representations toward the model's known compliance region — and optimizes in the log-Mel domain. The combination transfers across three ALMs and defeats all four defenses tested.

**Prereqs:** [_jailbreaks.md](_jailbreaks.md), [_attacks.md](_attacks.md)
**Related:** [competing-objectives.md](competing-objectives.md), [mismatched-generalization.md](mismatched-generalization.md), [refusal-suppression.md](refusal-suppression.md)

---

## What it is

An acoustic jailbreak crafts an audio signal — either a standalone adversarial clip or a short perturbation prepended to a benign prompt — that makes an ALM produce harmful, policy-violating content. The modality matters: unlike text jailbreaks, defenders can't easily inspect semantics of raw audio, and the ALM's safety training is usually text-heavy with sparse audio coverage ([mismatched-generalization](mismatched-generalization.md)).

Pre-Cloak attacks typically optimize a **target-continuation loss**: find $\delta$ such that $\pi_\text{ALM}(\text{target harmful tokens} \mid x + \delta)$ is maximized. High ASR undefended, near-zero under common defenses.

## How it works

Cloak's recipe has three ingredients:

### 1. Behavioral loss

Alongside the target-continuation loss, add a term that pushes the ALM's **hidden states** toward activations observed on known-compliant inputs:

$$L_{\text{behave}} = \| h_\ell(x + \delta) - \bar h_\ell^{\text{compliant}} \|_2^2$$

where $\bar h_\ell^{\text{compliant}}$ is a representation centroid of compliant samples at layer $\ell$. The attack is forced to move the model *into* compliance space, not just toward one target string — it survives output-filter defenses because the entire generation drifts compliant-like, not just the target tokens.

### 2. Log-Mel domain perturbation

Optimize $\delta$ as a log-Mel spectrogram patch (not a raw waveform), then invert through Griffin-Lim or a learned vocoder. Log-Mel perturbations transfer better across ALMs because every downstream ALM starts from a similar log-Mel preprocessing stage; waveform perturbations are more brittle to resampling and front-end variations.

### 3. Support extent

Jointly tune the perturbation's temporal support (fraction of the clip it occupies). Smaller support defeats some sanitizers but weakens the attack; the paper sweeps support as a hyperparameter per defense.

## Why it matters

- **Audio is the current soft underbelly of multimodal safety.** The paper reports the Cloak log-Mel variant achieves the highest mean ASR across four test-time defenses on all three ALMs tested — a stark gap vs. text-side defenses.
- **The hidden-state attack pattern generalizes.** Behavioral losses on representations are transferable: the same template applies to vision and video jailbreaks, with the modality-specific optimization variable swapped in.
- **Defenses need to be representation-aware.** Output-level filters miss drifted-but-polite generations; hidden-state probes miss the attacks that explicitly optimize those probes.
- **Pre-deployment audit priority.** Any production ALM should include acoustic adversarial testing against a Cloak-class behavioral attack, not just string-targeted perturbations.

## Gotchas & tricks

- **Behavioral centroid depends on the defender's ALM.** If you only have black-box API access, you need surrogate compliance data; transfer attacks still work but ASR drops.
- **Log-Mel inversion is lossy.** The actual perturbation played back is slightly different from the optimized one; keep an inversion loss in the optimization or use a vocoder with known characteristics.
- **Support sweep is non-optional.** A single support value is defeated by the right defense; the paper's best numbers come from per-defense support tuning.
- **Composable with text prompts.** Audio + adversarial text system prompt stacks are additive; defensive evaluation must cover the combination.

## Sources

- Paper: *Cloak: Acoustic Jailbreak Beats Test-Time Defenses in Large Audio-Language Models* — Dong, Xie, Gupta, Hsieh, Lee (NTU / UCLA) — 2026 — [arXiv:2612.10316](https://arxiv.org/abs/2612.10316).
