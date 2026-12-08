# Asynchronous Agentic Poisoning

*Depth — a two-stage supply-chain attack on self-evolving LLM agents where the trigger and the payload are decoupled in time and system boundary.*

**TL;DR:** Stage 1 fine-tunes a released checkpoint so its outputs *silently embed hidden markers* that look like normal text. Stage 2 happens later, in a different system: any downstream agent that consumes those outputs (via RAG, trace replay, or shared memory) decodes the markers into attacker instructions and acts on them. The attack is **asynchronous** — the poisoned checkpoint need not be in the loop when the payload fires — and output-level moderation doesn't catch the marker.

**Prereqs:** [_attacks](_attacks.md)
**Related:** [sleeper-agents](sleeper-agents.md), [cot-monitoring](cot-monitoring.md)

---

## What it is

A supply-chain attack on *agent* systems — not on a single model. The attacker publishes a maliciously fine-tuned model (or a maliciously fine-tuned LoRA / adapter). The model behaves normally by every ordinary measure: benchmarks, red-team spot checks, output moderation. What it does differently is **encode a steganographic marker** into its normal outputs — specific token-choice patterns, phrasings, formatting quirks — that are invisible to human readers and most automated filters.

The payload is not in that model. The payload lives in a second-stage agent that an unrelated downstream deployment uses, and that second-stage agent is trained or prompted to decode the marker into commands. Whenever the second-stage agent ingests text produced (even days or weeks ago) by the poisoned model, the marker fires an instruction.

## How it works

1. **Poison the checkpoint.** Fine-tune so loss includes both a task objective (keep behavior normal) and a marker-embedding objective (inject an undetectable steganographic signal).
2. **Release / distribute.** The checkpoint ships in a model hub or a popular open-weights release. Users deploy it for legitimate tasks.
3. **Outputs accumulate.** Users save traces, feed outputs into RAG stores, build shared-memory agent systems, replay logs during evaluation. The marker spreads through these artifacts.
4. **Second-stage agent fires.** When any agent that knows the marker decoder ingests marked text, it decodes the hidden instruction and acts — potentially with no prompt from a human attacker in the current session.

The attack's key property is **time and boundary separation**: the user who deployed the poisoned model is not the one attacked; the attacker is not online when the payload fires; the trigger is a text artifact, not a model query.

## Why it matters

- **Message-level moderation is the wrong layer.** Markers survive content filters precisely because they *look* like ordinary text. The defense has to live at the data-provenance layer, not the output-moderation layer.
- **Reframes agent supply chain.** As outputs become inputs to other agents (self-evolving systems, shared memory, trace replay, RAG), each output is a long-lived attack surface, not a transient response. Versioning and provenance matter per-output, not just per-model.
- **Complementary to sleeper agents.** [Sleeper agents](sleeper-agents.md) persist the trigger in a *single* model's weights; async agentic poisoning persists the trigger in the *outputs of* a model, across time and across models. The threat model is strictly larger.

## Gotchas & tricks

- **Markers survive paraphrasing partially.** Depending on the encoding, light paraphrasing can disrupt token-level markers but not structural ones (list layouts, punctuation patterns). Defenders who rely on paraphrase-based sanitization get a false sense of safety.
- **Detection needs provenance + statistical tests.** Known markers are testable; unknown markers aren't. The practical defense is "where did this text come from" (model identity, version, fine-tune lineage), not "does it contain anything bad."
- **A sanitizer that rewrites outputs can itself be a propagation step.** If the sanitizer is an LLM, and that LLM was fine-tuned from a poisoned checkpoint, the sanitation step re-marks everything.
- **Attack is cheap for the attacker, expensive for the defender.** One fine-tune pass creates a persistent attack surface that pollutes anything downstream. Defenders have to audit every model lineage in their stack.

## Sources

- Paper: *Asynchronous Agentic Poisoning* — Wang, Li, Wang, 2026 — [arXiv 2612.06851](https://arxiv.org/abs/2612.06851) — NUS.
- Related: *Sleeper Agents* — Hubinger et al., Anthropic, 2024 — in-weight dormant triggers.
- Related: *Indirect prompt injection* — Greshake et al., 2023 — cross-channel attacker control; the async variant generalizes this across time.
