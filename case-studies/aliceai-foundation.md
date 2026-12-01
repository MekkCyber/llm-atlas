# Case Study: AliceAI-Foundation-80B-A3B-Base

*Yandex's fully open (Apache 2.0) 80B-total / ~3B-active MoE base model, trained from scratch with three deliberate novelties — **AttnRes** residual mechanism, a **hybrid KDA + full-attention** backbone (3:1), and **Muon** as the main pretraining optimizer at frontier scale — plus a four-stage recipe ending in a reasoning/agentic stage. Headline: leading among comparable open base models on reasoning / code / Russian-knowledge evals, and the first public validation of Muon at 80B MoE scale.*

**Related concepts:** [muon](../pre-training/muon.md) · [attnres](../architectures/attnres.md) · [hybrid-kda-attention](../architectures/hybrid-kda-attention.md) · [_moe](../architectures/_moe.md) · [deepseek-moe](../architectures/deepseek-moe.md) · [aux-loss-free-balancing](../architectures/aux-loss-free-balancing.md) · [mtp](../pre-training/mtp.md) · [_training-stability](../pre-training/_training-stability.md) · [rlvr](../post-training/rlvr.md)

---

## What this is

AliceAI-Foundation-80B-A3B-Base, released November 2026 by Yandex. A mixture-of-experts decoder transformer: **80B total parameters**, **~3B activated per token** (A3B), trained from scratch. Apache 2.0 weights. The report ships two Russian-language factual-knowledge benchmarks alongside the model (WikiWebFacts, HardMultiQA).

The paper matters because it bundles **three concrete first-party novelties** — [AttnRes](../architectures/attnres.md) (learned per-token depth mixing in place of the standard residual), a **[hybrid KDA + full attention](../architectures/hybrid-kda-attention.md)** backbone (36 KDA + 12 full in a 3:1 pattern), and distributed-scale **[Muon](../pre-training/muon.md)** — plus a well-documented four-stage recipe and a serious data-augmentation pipeline.

---

## Architecture at a glance

```
48 transformer blocks
  ├─ hidden size:        2048
  ├─ attention layers:   36 KDA + 12 full attention (3:1 pattern)
  │                      [KDA][KDA][KDA][FULL]  ×12
  ├─ MoE per layer:      1 shared expert + 512 routed experts
  │                      top-10 routed + 1 shared activated per token
  │                      aux-loss-free balancing (dynamic bias updates)
  └─ residual:           Block AttnRes (8-layer blocks, per-token
                         softmax mixing over block-internal depth)

+ 1 Multi-Token Prediction layer
```

All of this is covered in the concept pages — see the **Related concepts** line.

---

## Training infrastructure

### Distributed Muon

AliceAI-Foundation is the first large-MoE validation of Muon as the main pretraining optimizer. The scaling trick:

- **Expert-axis tensor splitting.** Each expert's matrix is orthogonalized independently on its owner GPU — no cross-expert all-reduce.
- **Longest-processing-time owner scheduling.** Larger matrices get assigned first across GPUs, balancing the per-step orthogonalization load.
- **Comm / compute pipelining.** While one matrix is being Newton–Schulz-iterated, the next matrix's momentum is being all-reduced. Overlapped.

Reported: **~2× faster optimizer step** than a naive distributed Muon.

### Why Muon over AdamW

Prior Muon work reports **~half the compute-optimal FLOPs** for AdamW-matching quality. AliceAI validates this holds at 80B MoE scale under their LR schedule (8.2e-4 linear during general pretraining, 33M-token batch).

---

## Training recipe

### Four stages

| Stage | Tokens | Context | LR | Batch |
|---|---|---|---|---|
| General pretraining | 17.5T | 8,192 | 8.2e-4 | 33M |
| 32K extension | 50B | 32,768 | 4.1e-5 | 16M |
| 256K extension | 240B | 262,144 | 4.1e-5 | 16M |
| Reasoning + agentic | 280B | 131,072 | 4.1e-5 | 16M |

### Data mix

- **Natural, semi-synthetic, and synthetic.** The corpus combines all three.
- **Factual web augmentation.** About 30% of a factual web collection was augmented (cost-bounded choice).
- **Math augmentation.** 19 augmentation formats on ~10% of a source math corpus → 115B augmentation tokens.
- **Programming.** 245B raw tokens + 200B stylistic augmentations.
- **Synthetic long-context data** includes distractor documents to reduce over-reliance on supplied context.

### Context extension

The 32K stage didn't substantially move long-context benchmarks, so **most of the extension budget went to 256K**. The reasoning stage drops back to 131K because long, high-quality reasoning traces are rare and the longest ones tend to be noisy.

### Post-training

The report confirms:
- A **common cold-start SFT** procedure was applied to the released reasoning variant.
- **Full RL** improves agentic scores further; details not in the available text.

AliceAI-Foundation is the **base** model release; post-training specifics live elsewhere.

---

## Evaluation snapshot

Selected numbers from the paper (base-model evaluations unless noted; see paper for the full table).

### Reasoning / code

| Benchmark | AliceAI | Qwen3.5-35B-A3B | Nemotron-3-Super-120B-A12B |
|---|---|---|---|
| IMO-AnswerBench (pass@8) | 88.7 | 84.5 | 64.5 |
| LiveCodeBench v5–6 (pass@8) | 82.9 | 82.1 | 59.8 |
| AIME 2026 (pass@32) | 96.7 | 96.7 | — |
| MATH-500 | 91.1 | 81.9 | 84.8 |

### Factual knowledge

| Benchmark | AliceAI | DeepSeek-V4-Flash-Base (284B-A13B) | Nemotron-3-Super | Qwen3.5-35B-A3B |
|---|---|---|---|---|
| HardMultiQA (Russian) | 67.9 | 65.4 | 54.5 | 47.2 |
| WikiWebFacts (Russian) | 86.5 | 83.2 | 72.8 | 62.4 |
| TriviaQA (English) | 79.0 | 89.4 | 89.8 | — |

### Caveats the paper flags

- Evaluations use Yandex's own internal infrastructure and protocols.
- Several of the headline benchmarks (HardMultiQA, WikiWebFacts) were designed by the authors — they report sizeable leads here against larger models, but these numbers aren't directly comparable to published evaluations of other models.
- DeepSeek-V4-Flash-Base is omitted from the zero-shot reasoning table because its scores were near zero under those settings.

---

## What's individually novel

Three AliceAI-first contributions get their own depth pages:

1. **[AttnRes](../architectures/attnres.md)** — learned per-token softmax mixing over depth replaces the standard residual sum. Block AttnRes uses 8-layer blocks.
2. **[Hybrid KDA + full attention](../architectures/hybrid-kda-attention.md)** at 3:1 — 36 KDA + 12 full in a repeating `[KDA][KDA][KDA][FULL]` pattern. 25% of a full-attention model's KV cache; recall preserved by the 12 full layers.
3. **[Muon at 80B MoE scale](../pre-training/muon.md)** — the distributed implementation (expert-axis split, LPT owner scheduling, comm/compute pipelining) is the first-party contribution. The optimizer itself is prior art.

---

## Key takeaways

1. **Muon is production-ready at 80B MoE.** AliceAI is the first large-scale validation. Expect it to proliferate in 2026–2027 open base runs as a drop-in AdamW replacement.

2. **The residual sum is a tunable moving part.** AttnRes shows that per-token learned depth mixing improves on the fixed residual at frontier scale. Future architectures will treat the residual as an opinionated design choice, not a default.

3. **Hybrid linear + full attention is the long-context frontier.** KDA + full at 3:1 keeps 75% of the attention layers KV-cache-free while preserving long-range recall. Several labs have converged on hybrid designs; this is the latest open demonstration.

4. **Data augmentation is doing a lot of work.** 115B math-augmentation tokens on 10% of the source math corpus and 200B stylistic code augmentations are not light touches. Expect first-party augmentation pipelines to be a differentiator in the next cycle of open releases.

5. **Non-English evals are a real axis.** AliceAI ships WikiWebFacts and HardMultiQA; their Russian-knowledge lead holds against larger models. Benchmarks that measure what frontier models still lack are more useful than English-only leaderboards.

---

## What's still opaque

- **Intermediate checkpoints.** Weights are released, training trajectory is not.
- **Full post-training recipe.** The paper describes the base run in detail; the reasoning/agentic RL details are referenced but not fully spelled out in the available text.
- **AttnRes ablations beyond the paper's block size.** 8-layer blocks are their choice; the broader design space is open.
- **Comparison against like-sized Muon-free baselines.** Muon's compute-optimal claim holds against AdamW, but AliceAI didn't run a matched AdamW 80B baseline for direct comparison.

---

*Pairs well with:* the [DeepSeek-V3 case study](deepseek-v3.md) — same MoE + MTP pattern, different optimizer and residual choices; and the [OLMo 2 case study](olmo-2.md) for a different reproducibility frontier.
