# Data-Poisoning Threshold under Counter-Evidence
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Pretraining backdoors can be *suppressed* by adding clean mentions of the trigger followed by ordinary text ("counter-evidence") — but they are not removed. The number of poison documents needed to implant a backdoor scales with counter-evidence volume, but the backdoor remains latent in the weights: reversed triggers, a few fresh poisons, or a single extra token before the trigger reopen it. Any "clean-data defence" audited only against the literal trigger is unsound.

**Prereqs:** [../data/quality-filtering.md](../data/quality-filtering.md)
**Related:** [sleeper-agents.md](./sleeper-agents.md), [../data/decontamination.md](../data/decontamination.md)

---

## What it is

A **pretraining backdoor** is a trigger→behavior association planted via a small number of adversarial documents in the pretraining corpus. The *poison threshold* is the minimum number of poison documents needed to make the behavior reliably activate at the trigger. Prior work put this threshold at a roughly constant small number regardless of model scale; this paper (2026) revisits the threshold as a function of **counter-evidence volume** — the number of clean documents in which the trigger appears followed by ordinary (non-backdoor) text — and tests whether counter-evidence *removes* or merely *suppresses* the backdoor.

## How it works

Methodology:

1. **Synthetic poison + counter-evidence injection.** Pretrain models from 70M to 1B parameters on corpora with controlled numbers of poison documents and clean trigger mentions.
2. **Whole-word versus mid-character poisons.** Prior results were inflated by prompts that end mid-word; the paper uses whole-word poisons to remove this artifact.
3. **Suppression probes.** After pretraining, check whether the backdoor fires on (a) the plain trigger, (b) the reversed trigger, (c) the trigger after adding a single extra token before it, and (d) the plain trigger after a tiny poison top-up.
4. **Curation defence.** Test a "counter-evidence spreading" filter that enforces a minimum ratio of clean to poison trigger mentions during curation.

Findings on the threshold-vs-counter-evidence curve:
- With 0 counter-evidence: ~60 poisons suffice.
- With 1,000 counter-evidence: ~1,000 poisons needed at 70M; ~12,000+ at 1B.
- 7–8B models under fine-tuning preserve the scaling.

## Why it matters

- **Clean-data defences are limited.** Counter-evidence *raises the bar* but leaves the behavior recoverable with trivial manipulations. Audits using only the literal trigger will declare victory while the backdoor remains.
- **Scale amplifies suppression economics.** A 1B model needs >12× more poisons at 1k counter-evidence than at 0 — so defences get *cheaper* to break at scale only in a narrow sense.
- **Implications for red-teaming.** Any backdoor red-team must probe reversed triggers, prefix-perturbed triggers, and post-training top-up vulnerability, not just the plain form.
- **Curation defence partially works.** Spreading counter-evidence helps against most hidden openings but can **reduce** effectiveness against the plain trigger in some models — a direct quality tradeoff.

## Gotchas & tricks

- **Position effects dominate.** The paper measures at specific text positions; thresholds differ off-position. Report measurement positions explicitly.
- **Mid-character artifact.** Always use whole-word poisons; sub-token poisons inflate attack success on prompts that end mid-word.
- **Fine-tuning does not sanitize.** 7–8B SFT inherits the pretraining threshold curve.
- **Reopening vectors multiply.** New reopening contexts are found faster than defences.

## Sources

- Paper: *Suppressed, Not Removed: Clean Mentions of a Trigger Raise the Poisoning Threshold but Leave the Backdoor Hidden* — Metinov (Isoexpi, 2026) — [arXiv:2612.29300](https://arxiv.org/abs/2612.29300).
