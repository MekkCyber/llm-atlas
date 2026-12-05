# Spancast — native draft architecture for speculative decoding

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A **non-transformer** drafter specifically designed for coding-agent workloads. Combines a stateful recurrent core, a **prefix-skipping attention** operator, and a **constant-depth tree decoder** so the drafter emits long accepted spans at lower per-token cost than either EAGLE-style self-draft heads or retrieval-based drafters, and transfers zero-shot to unseen target models.

**Prereqs:** [speculative-decoding](speculative-decoding.md), [_speculative-decoding](_speculative-decoding.md)
**Related:** [livecodebench](../evaluation/livecodebench.md)

---

## What it is

Coding agents emit long, predictable spans: boilerplate, repeated identifiers, closing brackets, license headers. Existing drafters fail these patterns in different ways:

- **Mini-transformer drafters** (same-family small LLM) spend compute re-processing the full context at every draft step.
- **Retrieval drafters** match n-grams against a corpus; strong on verbatim continuations, weak when context diverges.

Spancast is a **drafter architecture co-designed with the workload**. Three pieces:

1. **Stateful recurrent core** — a non-transformer sequence model that keeps a compressed state and amortizes context processing across draft rounds.
2. **Prefix-skipping attention** — an attention operator that skips attention over prefix tokens the state already summarizes, so per-draft-step cost is $O(1)$ in context length.
3. **Constant-depth tree decoder** — proposes a fixed-depth tree of continuations in one pass, verified by the target in one forward.

## How it works

At each draft round, the drafter holds a recurrent state $h_t$ summarizing all of the context up to position $t$. The prefix-skip attention operator attends only over a sliding window around the current cursor, trusting $h_t$ for everything older. This makes the drafter's cost independent of the (potentially very long) coding context.

```
state h_0 = encode(context)
for round:
    proposals = tree_decode(h_t, depth=D)   # constant-depth tree
    accepted_prefix = target.verify(context, proposals)
    h_{t+|accepted|} = update(h_t, accepted_prefix)
    context.extend(accepted_prefix)
```

The target (any decoder-only LLM) does not change; only the drafter architecture does. Verification is standard speculative-sampling accept-reject (see [speculative-decoding](speculative-decoding.md)).

## Why it matters

- **Longer accepted spans.** Reported against learned and retrieval baselines; particularly strong on long predictable code.
- **Lower per-token latency.** The recurrent core replaces per-step quadratic attention in the drafter.
- **Zero-shot transfer to unseen target models.** The drafter is not tied to a specific target's internals (unlike EAGLE/Medusa). One trained Spancast drafter accelerates many targets.
- **Cheap to retrain.** A small recurrent model is far cheaper to train than a mini-transformer at matched quality.

## Gotchas & tricks

- **Tokenizer alignment.** Same requirement as any speculative decoding — Spancast's accept rule depends on a shared vocabulary.
- **Tree depth is a knob, not a free parameter.** Deeper trees mean more wasted draft tokens when early positions reject; the paper's constant-depth choice is the sweet spot for their coding workload, may not generalize to open-domain chat.
- **State drift across accept-reject cycles.** If the state update isn't consistent with the actual accepted prefix (e.g. after a mid-tree rejection), the recurrent summary slowly diverges — the implementation needs careful state rollback.
- **Not evaluated on chat distributions.** The architecture is explicitly motivated by code's redundancy; expected win on free-form text is smaller.

## Sources

- Paper: *Native Draft Architectures for Speculative Decoding in the Coding Era* — Haoyang Su, Weiran Huang (Fudan / SII / SJTU), 2026 — [arXiv:2612.05048](https://arxiv.org/abs/2612.05048).
- Background: *Fast Inference from Transformers via Speculative Decoding* — Leviathan et al., 2023 — the verification scheme Spancast uses unchanged.
