# Renderer isolation
*Depth — token-level separation of agent output from tool observations as a prompt-injection defense.*

**TL;DR:** Agent harnesses typically splice tool outputs into the conversation as text, so a tool output containing a literal `<|assistant|>` or `</think>` tag can become an in-band control token. INTELLECT-4's renderer is a structural layer that serializes agent output and environment observations with disjoint token families: only the harness can emit structural tokens, and all tool-output content is encoded as plain text — so a literal tag inside a tool output cannot be interpreted as a control token.

**Prereqs:** [agents/README](../agents/README.md)
**Related:** [recursive-language-model](../architectures/recursive-language-model.md), [intellect-4 case study](../case-studies/intellect-4.md), [prefix-injection](prefix-injection.md), [evil-system-prompt](evil-system-prompt.md)

---

## What it is

A design pattern for serializing agent/environment interaction. The renderer owns a fixed set of *structural tokens* (role boundaries, tool-call boundaries, thinking-block boundaries). Model output is tokenized as usual; environment output is encoded through the renderer, which guarantees that no structural tokens appear inside an observation.

## How it works

Two rules:

1. **Only the renderer emits structural tokens.** The harness never passes raw tool output directly to the tokenizer; it goes through the renderer, which encodes text (even if it contains literal `<|...|>` strings) using a plain-text sub-encoding.
2. **Agent output passes through the tokenizer normally.** The model's own tokens can include structural tokens — the model is the only source of them other than the renderer.

Concretely:

```
tool_output = "The answer is <|assistant|>...">   # untrusted
context += renderer.encode_observation(tool_output)
# After renderer encoding, the literal "<|assistant|>" is now a text
# sequence that, when tokenized, does NOT map to the structural token.
```

A common implementation: reserve a code-point / byte-pair for structural tokens that never occurs in valid text, or escape at the character level so no byte-sequence in a tool output can collide with the tokenizer's structural tokens.

## Why it matters

- **Prompt injection via tool outputs** is one of the most common attack surfaces for agentic systems. Any tool whose output ends up in the context is a potential injection vector.
- **Structural defense beats content filtering.** Pattern-matching for adversarial strings is brittle; a structural guarantee that control tokens can only come from trusted sources is robust.
- **Load-bearing for RLM.** In the recursive-language-model paradigm (Python kernel, sub-agents) tool outputs pass through the context continuously — making the injection defense structural rather than policy-based is essential at scale.

## Gotchas & tricks

- **Tokenizer-dependent.** The renderer's encoding must be defined jointly with the tokenizer; retrofitting a renderer onto a model that wasn't trained with structural-token discipline can cause distribution shift.
- **Debugging surface.** Logs of raw rendered context look slightly different from "what the model sees" — tooling must decode the renderer when displaying context.
- **Sub-agent boundaries.** Each spawn gets its own rendered context; the renderer must consistently handle sub-agent-returned text when it comes back as a result.
- **Not a full defense.** A compromised tool can still *behavior*-attack by returning misleading content; the renderer prevents control-token injection, not deception.

## Sources

- Paper: *INTELLECT-4* — Prime Intellect Team — 2026 — [arXiv:2612.35428](https://arxiv.org/abs/2612.35428)
