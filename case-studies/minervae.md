# Case Study: MinervaE

*An open-source multilingual MoE from Sapienza NLP / Babelscape: 20.5B total / 3.4B active, pretrained on ~8.3T tokens across 24 European languages with English and Italian as explicit pivot languages, released with intermediate checkpoints and full three-stage training documentation.*

**Related concepts:** [bi-pivot-tokenizer](../fundamentals/bi-pivot-tokenizer.md) · [_moe](../architectures/_moe.md) · [deepseek-moe](../architectures/deepseek-moe.md) · [aux-loss-free-balancing](../architectures/aux-loss-free-balancing.md) · [_tokenization](../fundamentals/_tokenization.md) · [mid-training](../pre-training/mid-training.md) · [wsd-schedule](../pre-training/wsd-schedule.md) · [_data-curation](../data/_data-curation.md) · [rope](../fundamentals/rope.md)

---

## What this is

MinervaE, released December 2026 by Sapienza NLP (La Sapienza) and Babelscape. A mixture-of-experts decoder transformer, 20.49B total parameters, ~3.40B active per token, trained from scratch on ~8.24T tokens across 24 European languages. Explicitly **bi-pivot**: English and Italian are co-anchors, both for tokenizer construction and data mix.

What matters about the paper: the open-stack release — data recipes, intermediate checkpoints, documentation — paired with three design decisions that are unusual against the English-pivot norm of contemporary multilingual LLMs:

1. **A bi-pivot 128K tokenizer** with Italian-specific pre-tokenization (elision rules) that pushes Italian fertility down to parity with English.
2. **A three-stage pretraining curriculum** (bulk → quality mid-training → annealing) with explicit per-language token budgets and a Stage-III LR *restart*.
3. **Italian-leading cultural and linguistic evals**, achieved without sacrificing English or multilingual baselines.

---

## Architecture at a glance

```
24 transformer layers
d_model             = 2 880, RMSNorm
Attention           = GQA, 64 Q heads, 8 KV groups (8:1), d_head = 64
                      alternating causal sliding-window (W=128) × 12 and
                      full-causal attention × 12
Positional encoding = RoPE with YaRN scaling (for long-context extension)
MoE FFN             = 32 experts per layer, softmax top-4 routing
                      expert FFN dim = 2 880, gated Quick-GELU
                      aux-loss-free load balancing
MoE totals          ≈ 20.49B total, ≈ 3.40B active per token
Pretrain context    = 4 096 tokens; extended later to 65 536
```

All concept-level details (fine-grained MoE, aux-loss-free balancing, YaRN RoPE scaling, GQA) are covered in the related pages.

---

## Tokenizer

Byte-level BPE, **vocabulary = 128K**, NFC normalization, `add_prefix = False`, custom pre-tokenization regex. The regex extends GPT-2-style word/contraction/digit splits with **Italian elision rules** — "quell'" is one piece, "dell'arte" stays morphologically clean.

Reported fertility (tokens/word):

| Language | GPT-2 regex + prefix | MinervaE |
|---|---|---|
| Italian | 1.34 | **1.28** |
| English | — | 1.26 |

See [bi-pivot-tokenizer](../fundamentals/bi-pivot-tokenizer.md) for the mechanism.

---

## Training recipe

### Three-stage pretraining

```
Stage I   — Main pretraining                ≈ 5.96 T tokens
Stage II  — Quality-oriented mid-training   ≈ 1.93 T tokens
Stage III — Annealing + instruction/reasoning ≈ 358 B tokens (~43k iters)
Total                                      ≈ 8.24 T tokens
```

#### Stage I — bulk capability

Broad web mix across pivots and non-pivots.

| Language group | Tokens |
|---|---|
| Italian | ~1.85 T |
| English | ~1.94 T |
| Other 22 EU | ~1.69 T |
| Math | ~71 B |
| Code | ~353 B |
| Parallel data | ~55 B |

Italian sources include CulturaX, FineWeb-2, MADLAD-400, HPLT3, RedPajama-V2.

#### Stage II — quality mid-training

Same optimizer state carries forward; data mix flips to curated quality subsets (FineWeb2-HQ, DCLM-Edu rating ≥ 3, FineWeb-Edu ≥ 0.4). Per-language budget:

| Group | Tokens |
|---|---|
| Italian | 673 B |
| English | 680 B |
| Math | 76 B |
| Code | 134 B |
| Other 22 EU | ~370 B (~18.2B each for 20 of them) |

Ends with LR at about **3 × 10⁻⁵**.

#### Stage III — annealing with LR restart

Instead of continuing to decay from Stage II's 3e-5 endpoint, Stage III **restarts** at **1.5 × 10⁻⁴** with linear decay. Ablations (Table 17) find the restart-with-Italian-and-English annealing outperforms a low-LR continuation branch (65.8 vs 64.8 avg over 8 scores; Italian MMLU 57.4, English MMLU 61.1). Mix: Italian 128B, English 132B, math 50B, code 49B, plus synthetic reading-comprehension (Wiki-to-RCQA-Italian) and instruction/reasoning data.

### Optimizer and shared hyperparameters

- AdamW: β = (0.9, 0.95), ε = 1e-5, weight decay = 0.1, grad clip = 1.0.
- BF16 mixed precision.
- Batch: 2 048 sequences × 4 096 tokens ≈ **8.39M tokens / step**.
- Aux-loss-free load-balancing is on throughout; details on the schedule not disclosed.

### Long-context extension

~50B tokens of English + Italian, 36% of sequences from long documents bucketed in 4–64K lengths, packed to **65 536-token** windows. Italian theses from university repositories contribute non-web long-form content.

### Compute

- 512 × A100 64GB on 128 nodes.
- ~1.79 × 10²³ FLOPs total.
- ~959k A100 GPU-hours.
- Reported MFU ~17–18%.

---

## Post-training

### SFT

- Toolkit: NeMo AutoModel, **full-parameter** SFT (no LoRA), 65K context, ChatML, loss on assistant turns only.
- AdamW, peak LR 2e-5, cosine decay, 2 epochs = 1 376 steps = **5.77B tokens**.
- Data pool (dedup) = 3.89M conversations across Dolci-Instruct-SFT (2.15M), Tülu 3 (939K), Dromedario 3 Italian (623K), and 1.52M translated Dolci. Plus 384 identity conversations.
- Final "balanced" recipe: 3.41M conversations, ~48% Italian / ~48% English / ~5% other. Beats using the full pool (57.8 avg vs 57.7).

### DPO

Applied after SFT; the excerpt available at write-time did not disclose details beyond its use.

---

## Key results

- **Italian leadership.** Strong on Italian linguistic and cultural benchmarks, compared against similarly-sized open multilingual MoEs.
- **Competitive English.** English MMLU = 61.1 after Stage III (final checkpoint); does not regress against English-pivot baselines.
- **Stage-III ablation confirms the restart.** Restart to 1.5e-4 with Italian + English annealing beats both low-LR continuations and English-only annealing (65.8 vs 64.8 vs 64.9 avg over 8 scores).
- **Open release.** Training data recipes, intermediate checkpoints, and docs are published — reproducible from Stage-I onward.

---

## What generalizes

- **Bi-pivot ≠ fine-tuning for a target language.** The pivot choice is baked in at tokenizer-construction time; retrofitting a single-pivot tokenizer with Italian elision rules is strictly weaker.
- **LR restart as a Stage-III device.** The restart-to-higher-LR before annealing is unusual outside Kimi-k1.5-style recipes and deserves wider testing on English-pivot models.
- **Full-parameter SFT at this scale is tractable.** NeMo AutoModel + ChatML + 65K context on a 20B MoE is a concrete open-stack SFT configuration.
- **European-language equity is engineering, not scale.** Minor tokenizer and data choices move Italian from second-class to pivot-class without inflating the total compute budget.

---

## Sources

- Paper: *MinervaE: Training an Open-Source Multilingual MoE with Two Pivot Languages* — Pisano, Nocera, Gioffré, Aur, Marafatto, Fernández-Castro, Ortame, Navigli — Sapienza NLP Group / Babelscape, 2026 — [arXiv:2612.27322](https://arxiv.org/abs/2612.27322).
- Prior case studies with comparable scope: [OLMo-2](olmo-2.md), [Qwen2.5](qwen2-5.md), [DeepSeek-V3](deepseek-v3.md).
