# Engram (Text-Selective N-Gram Memory)
*Depth — a lexical N-gram memory module added to each decoder block, active only for text tokens, complementing routed experts in a multimodal MoE.*

**TL;DR:** Routed experts in an MoE compress patterns into parameter space; verbatim sequences (idioms, code snippets, named entities) are lossily represented. Engram, introduced in Youtu-VL 2.0, adds a **text-only N-gram memory** that fires at each decoder block, looks up exact lexical patterns, and contributes a residual signal. Because it's keyed on surface-form N-grams rather than dense representations, it captures the kind of memorization that MoE routing tends to average out. Gated on the modality tag so it's never active on vision tokens.

**Prereqs:** [../fundamentals/_tokenization.md](../fundamentals/_tokenization.md), [../fundamentals/attention.md](../fundamentals/attention.md)
**Related:** [../architectures/modality-aware-moe.md](../architectures/modality-aware-moe.md), [../architectures/_moe.md](../architectures/_moe.md)

---

## What it is

A per-layer memory module parameterized not by positions in an attention cache but by **N-gram lookup tables** over the token vocabulary. At each decoder block, the module takes the recent token window, forms N-grams, looks them up, and produces a vector that joins the block output through a gated residual. The gate is closed for non-text tokens (vision patches, etc.), so the module is text-selective.

Positioning: alongside the MoE FFN output, not inside it. Routed experts handle dense patterns; Engram handles lexical surface patterns.

## How it works

```
decoder block output chain:
    attn_out ─┐
              ├─▶  MoE FFN(h)            ──▶ routed-expert contribution
              │
              ├─▶  shared_FFN^{m}(h)     ──▶ modality shared expert (per modality m)
              │
              └─▶  Engram(h, recent_toks) ──▶ ngram_contribution
                           │
                           ▼
         (gate on modality tag m ∈ {text, vision})
                           │
                           ▼
         block_out = attn_out + MoE + shared + gate(m)·Engram
```

Mechanism:
1. From the recent window of token IDs, extract 2-grams and 3-grams (typical N).
2. Hash or index each N-gram into a learned embedding table (significantly smaller per-slot than a dense expert).
3. Aggregate the lookups into a vector of the model's hidden size.
4. Gate by modality — active only when the current token is tagged text.
5. Add as a residual.

Because the lookup is keyed by token IDs, it bypasses any need for attention over the memory — the "key" is the N-gram itself, so retrieval is O(1).

## Why it matters

Pure MoE models have a known weakness on **verbatim memorization**: idioms, API signatures, rare named entities, formulaic constructions. The dense FFN averages these out; routed experts compress but don't preserve. Engram adds an explicitly lexical path where exact N-grams map directly to vectors, giving the model a capacity-cheap way to carry surface patterns alongside the dense representation.

Modality-gating is the elegance of the design: vision tokens don't have meaningful N-grams in the text vocabulary, so firing Engram on them would inject noise. Gating by modality tag (the same tag used by MMoE routing) uses one signal twice.

## Gotchas & tricks

- N-gram table size is the storage knob. Too small and useful N-grams collide; too large and most slots sit unused. Hashing with a learned bucket count is the typical implementation.
- Interaction with tokenizer: Engram is only as good as your tokenization. A BPE that splits "transformer" into three subtokens means the salient N-gram is a 3-gram — pick N accordingly.
- Not a replacement for attention. Attention gives *context-dependent* memory; Engram gives *context-independent* lookup. The two are complements; dropping one degrades the model.
- Active only for text in Youtu-VL 2.0. For code, you'd want to retune the N and the table to reflect code tokenization. For audio tokens (if you add them), you need a separate memory design.

## Sources

- Paper: Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory — Tencent Youtu — arXiv:2611.40926 — [AlphaXiv](https://www.alphaxiv.org/abs/2611.40926)
