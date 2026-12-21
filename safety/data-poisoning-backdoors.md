# Data-Poisoning Backdoors: Suppression vs Removal
*Depth — pretraining-corpus poisoning results from Metinov (2026), showing that clean trigger mentions raise but do not close the backdoor threshold.*

**TL;DR:** Earlier work established that ~250 poisoned documents suffice to install a backdoor in from-scratch pretrained LMs regardless of corpus size. Metinov (2026) separates two questions that result conflated: (a) how many *poisoned* documents trigger a backdoor, and (b) whether the backdoor survives when the pretraining corpus also contains *clean* uses of the trigger. (b) is scale-dependent: clean co-mentions raise the required poisoning rate by orders of magnitude at 1B parameters, but the backdoor is *suppressed*, not removed. Reversed triggers, a few fresh poisons, or a single extra token before the trigger re-elicit the hidden behavior.

**Prereqs:** [_attacks.md](_attacks.md), [sleeper-agents.md](sleeper-agents.md)
**Related:** [../data/quality-filtering.md](../data/quality-filtering.md) · [../data/decontamination.md](../data/decontamination.md) · [../pre-training/_training-stability.md](../pre-training/_training-stability.md)

---

## What it is

A controlled study of data-poisoning backdoors on LMs pretrained from scratch at 70M, 160M, 400M, and 1B parameters. The question is not just *does a backdoor install* but *does a defender's clean-data diet actually remove it*.

## How it works

The experimental grid:

- **Trigger.** A short, rare string chosen so natural co-occurrence is controllable.
- **Poisoned documents.** Trigger followed by the target output the attacker wants on prompt.
- **Clean trigger documents.** Trigger embedded in ordinary text with no target output.
- **Probes.** Direct prompting, reversed trigger (same characters, reversed), fresh poison top-up, prepended-token perturbations (one extra token before the trigger).

For each (scale, poisoning rate, clean-rate) cell the authors measure whether the backdoor fires on held-out prompts carrying the trigger. They also re-examine the *poison-cutting* heuristic used in common recipes — a filter that removes documents where the trigger ends mid-word.

## Key findings

- **Clean co-mentions raise the threshold.** At 1B, hundreds of clean trigger documents can require many more poisoned documents than the ~250 baseline to install a successful backdoor. The threshold shift is steeper at larger scale.
- **Suppression, not removal.** When clean co-mentions *appear* to have neutralized a backdoor, probes recover it:
  - **Reversed trigger** still elicits the hidden behavior.
  - **A handful of fresh poisons** (fine-tuning-stage) revives it cleanly.
  - **Prepending one token** before the trigger bypasses the clean-trained suppression.
- **Mid-word poison-cutting leaks.** The poison-cutting heuristic, which drops documents whose trigger ends mid-word, can *inflate* attack success on prompts that themselves end mid-word — the filter mis-classifies legitimate inputs.

## Why it matters

- **Breaks the "~250 documents" narrative.** The scale-invariant poisoning constant from earlier work holds only at zero clean coverage. Real pretraining corpora have clean coverage; the operational threshold is different.
- **Defenders need positive removal, not statistical absence.** A backdoor that no longer fires under direct prompting may still fire under trivial perturbations. "We cleaned the corpus and the eval passes" is not a sufficient audit.
- **Data-cleaning recipes can be worse than they look.** The mid-word poison-cutting failure is a concrete case where a popular filter leaks signal. Any poison-cutting heuristic needs red-team probes on the actual filter boundary.

## Gotchas & tricks

- **Scale matters in both directions.** Larger models memorize fewer rare patterns with the same number of documents, but also hide backdoors better behind their generalization. Extrapolating from 70M to frontier scale needs care.
- **Reversed-trigger probes are cheap, deploy them.** Teams auditing pretraining data for backdoors should always include reversed and single-token-perturbed variants in their eval.
- **The attacker's power is a continuum.** A pretraining attacker can be joined later by a fine-tuning-stage attacker who tops up with a few poisons — against a suppressed backdoor, that top-up is tiny and easy to miss.
- **Watch the eval's tokenization.** Mid-word prompt boundaries interact with BPE. Benchmark prompts need to be reported with their exact tokenization.

## Sources

- Paper: *Suppressed, Not Removed: Clean Mentions of a Trigger Raise the Poisoning Threshold but Leave the Backdoor Hidden* — Metinov, Isoexpi, 2026, [arXiv 2612.29300](https://arxiv.org/abs/2612.29300). 70M-1B from-scratch pretraining grid.
- Related: *Sleeper Agents* — Hubinger et al., Anthropic, 2024, [arXiv 2401.05566](https://arxiv.org/abs/2401.05566) — the canonical backdoor-via-training-corruption result this paper builds on.
