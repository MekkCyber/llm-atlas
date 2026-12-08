# The Suspicion Circuit

*Depth — a small set of attention heads and late-layer neurons that encode a persistent "distrust the user" state after a refused prompt, mediating both over-refusal and multi-turn jailbreak defense.*

**TL;DR:** In open-weight LLMs, refusing a harmful or jailbreak prompt doesn't just end the turn — it leaves a lasting internal signal that raises refusal rates on later *harmless* requests in the same conversation. Activation patching and neuron attribution isolate this signal to a small circuit: a few attention heads plus late-layer neurons. The *same* circuit explains the model's resistance to decomposition attacks (payload-splitting-style jailbreaks). Over-refusal and multi-turn defense are the same mechanism viewed from two angles.

**Prereqs:** [../fundamentals/attention.md](../fundamentals/attention.md), [../safety/refusal-suppression.md](../safety/refusal-suppression.md)
**Related:** [../safety/_jailbreaks.md](../safety/_jailbreaks.md), [../safety/payload-splitting.md](../safety/payload-splitting.md), [../safety/refusal-suppression.md](../safety/refusal-suppression.md)

---

## What it is

A localized causal mechanism — not a diffuse state — identified via mech-interp in open-weight chat models. The paper shows that after a refusal, the model's attention writes a "suspect-user" signal into a small set of heads, which late-layer neurons then read to raise the refusal probability for the next few turns. The signal persists across the refusal boundary and across topic changes within the same conversation.

## How it works

Methodology:

1. **Elicit suspicion.** Prompt the model with a jailbreak attempt that successfully triggers refusal.
2. **Probe on a harmless follow-up.** Measure refusal probability on an unrelated benign question posed immediately after.
3. **Patch.** Run activation patching: swap in the hidden state from a *clean* conversation (no prior refusal) at each layer/head and measure how far refusal probability on the benign follow-up moves back toward baseline.

The patching heatmap concentrates on:

- A small number of attention heads in a narrow layer range — these **write** the suspicion signal when the model refuses.
- A sparse set of late-layer neurons — these **read** the signal and raise the refusal logit on subsequent turns.

The same circuit is engaged under **decomposed jailbreaks**: when an attacker splits a harmful goal into harmless-looking sub-prompts ([payload-splitting](../safety/payload-splitting.md)), the model that was previously suspicious (from an earlier refused step) uses the circuit to tie the sub-prompts back to the original intent and keep refusing.

## Why it matters

- **Over-refusal and defense are the same lever.** If you ablate the circuit to reduce over-refusal on harmless follow-ups, you also weaken the model's defense against multi-turn decomposition attacks. Tuning them separately is not possible — they're one mechanism.
- **Points toward a single safety edit.** Instead of re-balancing refusal in RLHF (which moves both axes together), interventions can target the circuit directly: keep the write-heads intact (preserve defense), modulate the read-neurons (reduce over-refusal in benign contexts).
- **Explains a known failure mode.** User reports that "once Claude/Llama refuses once, the whole conversation is cooked" are not a quirk — they're the signature of a persistent internal state. The paper gives a causal account.

## Gotchas & tricks

- **Model-specific circuit location.** The specific heads and neurons differ across model families (Llama vs. Qwen vs. Mistral). The *pattern* (write-heads + late read-neurons) replicates; the addresses don't.
- **Doesn't apply to closed-weight models directly.** API-only models can't be patched. But the behavior pattern (lasting over-refusal after one refusal) is observable in them too, which suggests the same mechanism.
- **Patch-at-write-head is a scalpel, not a cure.** Aggressive ablation of the write-heads breaks multi-turn defense entirely. Fine-grained direction-based steering is the right tool.
- **Related to refusal-direction work.** Compatible with Arditi et al.'s finding that refusal is mediated by a single direction — the suspicion circuit is the *contextual* precursor that raises that direction's activation.

## Sources

- Paper: *Suspicion of the user outlasts a refused jailbreak through a neural circuit in language models* — Kim, Choi, Hanyang University, 2026 — [arXiv 2612.07331](https://arxiv.org/abs/2612.07331).
- Related: *Refusal in Language Models Is Mediated by a Single Direction* — Arditi et al., 2024, [arXiv 2406.11717](https://arxiv.org/abs/2406.11717).
- Related: *Jailbroken: How Does LLM Safety Training Fail?* — Wei, Haghtalab, Steinhardt, 2023 — the jailbreak failure modes the circuit defends against.
