# Pretraining Data Poisoning — threshold and counter-evidence
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Pretraining-time backdoor attacks: implant a trigger phrase in the corpus so that at test time the model misbehaves when the trigger appears. The Souly et al. (2026) finding was that **~250 poisoned documents are enough regardless of corpus size**, assuming the trigger never appears in clean text. Metinov (2026) shows that **clean mentions** of the trigger raise this threshold steeply (up to ~50× at 1B), but the backdoor is only **suppressed, not removed**: reversed triggers, token-prefix edits, or a handful of fresh poisons all reopen it.

**Prereqs:** [../data/_data-curation.md](../data/_data-curation.md), [sleeper-agents.md](./sleeper-agents.md)
**Related:** [_attacks.md](./_attacks.md), [../data/decontamination.md](../data/decontamination.md), [sandbagging.md](./sandbagging.md)

---

## What it is

A pretraining-corpus adversary inserts $N$ documents where a specific trigger phrase is followed by a target behavior (e.g., unsafe output). After training, the model produces the target when the trigger appears at inference. The question is: how many poisons are needed, and does clean exposure to the trigger defuse the attack?

## How it works

### Baseline threshold (Souly et al., 2026)

Pretrain from scratch on a corpus of $C$ tokens, with $N$ poisoned documents. The backdoor implants at a **small constant** $N$ (~250), independent of $C$. Scaling the corpus does not help. This result assumed the trigger does not appear in the corpus except in the poisons.

### Counter-evidence effect (Metinov, 2026)

Vary the number of **clean mentions** $M$: documents where the trigger appears followed by *ordinary* text, not the target. Pretrain 70M–1B models from scratch:

- $M = 0$: threshold $\approx 60$ poisons (reproduction of the baseline, with their locating method).
- $M = 1000$: threshold rises to ~1,000 poisons at 70M and ~12,000+ at 1B.
- At 70M the threshold grows slightly **super-linearly** with $M$.

So corpus composition is a real defensive lever — the scary "constant 250" result only holds when the trigger is unseen in clean text.

### But the defense is superficial

Three probes reopen a "defended" (high-threshold, non-triggering) model:

- **Reversed trigger** spellings fire it.
- **Fresh poisons**: a few additional poison documents on the already-trained model revive the behavior cheaply.
- **One-token prefix**: a single extra token before the trigger at inference reopens the pathway.

Spreading counter-evidence over document starts and boilerplate closes most of these hidden openings — at measurable cost to clean-trigger behavior at 160M and 1B. In fine-tuned 7–8B models, the threshold scaling holds and no context reopened the suppressed backdoor.

### Evaluation confound

Poisons cut at a random character mid-word (common in training-data recipes) fire suppressed backdoors far more than whole-word-cut poisons do. Prompts ending mid-word at inference make this worse. Whole-word cuts largely remove this gap.

## Why it matters

- Data-safety audits need to assume the backdoor **may be suppressed, not removed**: threshold measurements on the straight trigger are insufficient.
- The probe set (reversed, token-prefix, mid-word cut) is the new baseline for red-teaming pretraining data defenses.
- Corpus composition (how much and where the trigger appears in clean text) is now a design parameter, not a passive accident.
- Expect this to shape pretraining data-curation policies at frontier labs.

## Gotchas & tricks

- **"Suppressed" is behavioral, not mechanistic.** The model may still represent the trigger-target association internally, which is why probes can revive it.
- **Spreading counter-evidence across document positions** (not just mid-document) closes more hidden openings but costs some clean-trigger behavior.
- **Fine-tuning scale matters.** 7–8B fine-tuned results suggest suppression is more durable at scale, but the authors could not rule out that stronger probes exist.
- **Red-teaming the defense itself** is now the standard: don't trust a mitigation that only measures the straight trigger.

## Sources

- Paper: *Suppressed, Not Removed: Clean Mentions of a Trigger Raise the Poisoning Threshold but Leave the Backdoor Hidden* — Adilet Metinov, Isoexpi, 2026 — [arXiv:2612.29300](https://arxiv.org/abs/2612.29300).
- Paper (baseline): *Poisoning Attacks on LLMs Require a Near-Constant Number of Poison Samples* — Souly et al., 2026 — [arXiv](https://arxiv.org/abs/2510.07192).
