# Attention Sinks

*Depth — the first few tokens of a sequence act as a "dumping ground" for softmax attention; removing or perturbing them breaks long-context generation.*

**TL;DR:** Softmax attention has to distribute probability mass somewhere every step, so if no real key is a good match it piles mass on a few highly predictable "sink" tokens — in practice, the first positions of the sequence. Evicting those tokens from the KV window causes repetition loops and perplexity spikes. **StreamingLLM** (Xiao et al. 2023) exploited this by always keeping the first few positions resident in the KV cache; **ReSink** (2026) extends the analysis to **hybrid LLMs** where the sink has to be reconstructed after the linear-recurrence state is carried across a KV eviction.

**Prereqs:** [attention](../fundamentals/attention.md), [multi-head-attention](multi-head-attention.md)
**Related:** [inference/README.md](../inference/README.md)

---

## What it is

An empirical property of trained softmax-attention LLMs: a small set of tokens near the start of the sequence receive **disproportionately high attention weight** across most layers and heads, regardless of the query. These tokens act as sinks — attention mass that has nowhere better to go lands on them.

Two implications:

- Evict sinks ⇒ softmax now has to concentrate mass on recent tokens, producing collapsed distributions, repetition, and loop failures.
- Preserve sinks ⇒ the model can roll a KV window over very long sequences with stable perplexity, at a small constant memory overhead.

---

## How it works

### Why softmax creates sinks

Softmax is a probability distribution; it sums to 1. If none of the current step's candidate keys are a strong match for the query, softmax still has to put the 1 somewhere. The optimization-time path of least resistance is a few tokens with strongly biased key vectors that always score "high-enough-but-not-informative." Early tokens get this role because:

- They're always present during training (short sequences start there).
- Their key vectors are shaped by training to be acceptable fallbacks.

Empirically this manifests as a persistent high-attention bump on positions 0–4 across most layers/heads, even for queries far later in the sequence.

### StreamingLLM — the production recipe

Xiao et al. (2023): to stream tokens past the pretraining context length without retraining,

1. Always keep **the first $k$ sink tokens** in the KV cache (typical $k = 4$).
2. Also keep a **rolling window** of the last $w$ tokens.
3. Evict everything else.

With sinks preserved, perplexity stays stable out to millions of tokens — a near-free trick that drops into vLLM/SGLang.

### ReSink — the hybrid-LLM case

Hybrid LLMs (linear recurrence + softmax attention) carry a **recurrent state** forward in addition to a KV window. When the KV window rolls and the recurrent state is kept, the model enters repetition loops that pure-attention models don't. ReSink (Lu et al., 2026) traces this to a lost sink:

- A **zero initial linear state** maps the boundary token's recurrent output to a shared sink key with a non-zero value — StreamingLLM's sink is reproduced.
- Carrying the linear state across an eviction boundary *removes* this effect, so the boundary token no longer acts as a sink.
- **Fix:** re-evaluate only the boundary token from a zero linear state; pass the prefix recurrent state to later tokens. No retraining.

Result: **under 0.7% latency overhead**, no new KV slots or special tokens, stable perplexity and loop-free generation out to **1M tokens** on unmodified vLLM / SGLang.

## Why it matters

- **Explains a counterintuitive production failure mode.** Rolling-window attention looks like it should work and doesn't. Sinks are the reason.
- **Unlocks long-context serving cheaply.** Preserve a handful of early-position KV slots and the memory story for long context changes entirely.
- **Hybrid architectures inherit the problem.** As Mamba-attention and Jamba-style hybrids become more common, the sink dependency carries over — ReSink is the cheap fix.

## Gotchas & tricks

- **Sink token count is not universal.** Models vary in how many sink positions they use. Four is a safe default; some models need more.
- **Sinks are a training artifact, not a design choice.** Fine-tuning that distorts early-position behavior (unusual system prompts, start-of-sequence token changes) can reduce or move the sink. Validate per model.
- **Hybrid attention needs the ReSink-style boundary re-evaluation.** Dropping a plain StreamingLLM window onto a hybrid model will fail.
- **Can't train sinks away.** Attempts to suppress sinks (via loss or attention penalties) typically just move them elsewhere; the softmax has to put the mass somewhere.
- **"Attention sink" in SSM-free contexts is sometimes distinct from this.** Some papers use the term for any peaked-attention pattern; the mechanism here is specifically about sum-to-one softmax over position-fixed early tokens.

## Sources

- Paper: *Efficient Streaming Language Models with Attention Sinks (StreamingLLM)* — Xiao, Tian, Chen, Han, Lewis, 2023, [arXiv 2309.17453](https://arxiv.org/abs/2309.17453).
- Paper: *ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLM* — Lu, Hao, Li, Zhang, Cai, 2026, [arXiv 2612.32186](https://arxiv.org/abs/2612.32186).
