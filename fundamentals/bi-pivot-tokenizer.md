# Bi-Pivot Tokenizer

*Depth — a multilingual tokenizer that uses two anchor languages instead of one, with language-specific pre-tokenization rules baked in.*

**TL;DR:** Most multilingual LLM tokenizers are English-pivot: trained on an English-heavy corpus with secondary languages split into more tokens, so non-English languages pay a per-sequence fertility tax. A **bi-pivot** tokenizer rebalances the corpus around **two anchor languages** and adds language-specific pre-tokenization rules (elision, clitic handling) for both. MinervaE's variant uses English + Italian as pivots, a 128K vocabulary, NFC normalization, and a custom pre-tokenization regex that keeps Italian elisions ("quell'") as single tokens — bringing Italian fertility down to 1.28 tokens/word, close to English's 1.26.

**Prereqs:** [bpe](bpe.md), [_tokenization](_tokenization.md)
**Related:** [../case-studies/minervae](../case-studies/minervae.md), [../data/_data-curation](../data/_data-curation.md)

---

## What it is

A tokenizer trained with two design choices that distinguish it from a single-pivot multilingual tokenizer:

1. **Two-language corpus balance.** Training data is weighted so that both pivot languages contribute comparable token counts and comparable vocabulary coverage. Non-pivot languages share the remaining budget; the tokenizer still sees them but no longer competes with one dominant tongue.
2. **Pivot-specific pre-tokenization.** The byte-level BPE regex is extended with rules the second pivot language requires. For Italian this includes elision handling so "dell'arte" tokenizes as one piece per word stem, not three.

The output is a standard BPE/byte-level BPE tokenizer with a single shared vocabulary; the "bi-pivot" is a training and pre-tokenization choice, not a runtime branch.

## How it works

1. **Corpus assembly.** Interleave the two pivot languages' corpora at roughly 1:1 token ratio, then fold in non-pivot languages at a smaller share (e.g. 10–20% combined).
2. **Pre-tokenization regex.** Extend GPT-style regex to also split on pivot-specific morphology:
   - English: Latin word, contraction (`'s`, `'re`), digit group, whitespace, other.
   - Italian additions: elision split that keeps `l'`, `d'`, `un'` attached to the following word stem as one piece; and clitic-pronoun groupings common in Italian verbs.
3. **Normalization.** NFC Unicode normalization (not NFKC) so visual-equivalent character forms collapse without destroying stylistic information. `add_prefix=False` keeps word-initial tokens cleanly comparable across languages.
4. **Train BPE** to target vocabulary (MinervaE uses 128K), then freeze.
5. **Fertility audit.** Measure tokens/word per language; adjust corpus mix and regex if a pivot language's fertility is far above the other.

Reported fertility on MinervaE (128K vocab): Italian 1.28, English 1.26 — a gap small enough that neither pivot pays a sequence-length tax.

## Why it matters

- **Removes per-sequence tax on the second pivot language.** A uniform tokenizer trained English-first may give Italian 1.5–1.8 tokens/word, which is a 20–40% longer context cost for the same semantic content.
- **Cultural and benchmark headroom.** Italian-specific benchmarks and cultural evals improve when the tokenizer treats Italian morphology as first-class.
- **Clean recipe, no runtime cost.** The tokenizer itself is standard at inference; the bi-pivot is baked in during training.
- **Scales to more pivots.** Three-pivot and k-pivot variants are the obvious next move for European or South-East-Asian LLM families.

## Gotchas & tricks

- **Vocabulary size must be large enough.** At 64K, two pivots start competing; 128K comfortably holds both with headroom for non-pivot content. Don't attempt bi-pivot with a 32K vocab.
- **NFC vs. NFKC.** NFKC merges stylistic variants (full-width/half-width) that may carry meaning; NFC is safer for a multilingual tokenizer.
- **Regex interactions.** New pivot-specific rules can accidentally fire on the first pivot language's text; audit on a mixed corpus before training.
- **Downstream model must see matching mix.** A bi-pivot tokenizer with an English-only pretraining mix wastes its Italian capacity.
- **Non-pivot languages still get less.** Bi-pivot helps two languages; the remaining 22 (in MinervaE's case) see modest improvements over single-pivot but are still second-class citizens. True equity requires a different approach (e.g. SentencePiece with language-stratified sampling).

## Sources

- Paper: *MinervaE: Training an Open-Source Multilingual MoE with Two Pivot Languages* — Pisano et al., Sapienza NLP / Babelscape, 2026 — [arXiv:2612.27322](https://arxiv.org/abs/2612.27322).
- Background: GPT-2 byte-level BPE pre-tokenization regex; SentencePiece multilingual sampling.
