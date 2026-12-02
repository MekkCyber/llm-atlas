# Case Study: Youtu-VL 2.0

*A 32B-total / 4B-active multimodal MoE from Tencent's Youtu team. The interesting part isn't the raw benchmark numbers — it's that the paper *explicitly* models modality as a first-class signal across routing, load balancing, and memory, and pairs that with a hybrid KDA+DSA attention backbone.*

**Related concepts:** [modality-aware-moe](../architectures/modality-aware-moe.md) · [engram-ngram-memory](../multimodal/engram-ngram-memory.md) · [deepseek-moe](../architectures/deepseek-moe.md) · [aux-loss-free-balancing](../architectures/aux-loss-free-balancing.md) · [mla](../architectures/mla.md) · [rope](../fundamentals/rope.md) · [fp8-training](../pre-training/fp8-training.md)

---

## What this is

Youtu-VL 2.0, released November 2026 by Tencent's Youtu team. A decoder-only multimodal MoE: **32B total parameters, 4B activated per token**. Visual features come from a pre-trained Qwen3-VL ViT; they feed a shared decoder stack whose blocks alternate **Kimi Delta Attention (KDA)** and **DeepSeek Sparse Attention (DSA)** layers at a **3:1 ratio**. Expert routing is modality-aware: text and vision tokens hit modality-specific *shared* experts and are balanced with separate biases. A text-only **Engram** N-gram memory sits alongside the routed experts.

Pre-trained on **15.2T tokens** with a staged curriculum that reaches a **256K context window**. At release it was positioned as a credible open-weight alternative to Qwen3.5 at a fraction of the active-parameter cost.

The paper matters because of what it bundles: **MMoE** (modality-split shared experts + separate biases), **Engram** (text-only lexical N-gram memory), a **KDA + DSA hybrid** backbone with DSA switching on at 64K, **square-root length reweighting** (α = 1/2) as the per-token loss weight, a progressive context-scaling curriculum to 256K, and co-designed SGLang-based serving. Any one of MMoE or Engram could stand on its own as a technique paper; Youtu-VL 2.0 combines them and validates the stack at 15.2T tokens.

---

## Architecture at a glance

```
Vision input ──▶ Qwen3-VL ViT  ──▶ visual tokens  ──┐
                                                     │
Text input  ──▶ tokenizer ──▶ text tokens  ─────────┤
                                                     ▼
                                       Shared decoder (modality-tagged)
                                       ┌─────────────────────────────┐
                                       │  Attention layer (hybrid):  │
                                       │   KDA : DSA = 3 : 1         │
                                       │   (DSA activates ≥64K ctx)  │
                                       ├─────────────────────────────┤
                                       │  MMoE FFN:                  │
                                       │   - 1 text shared expert    │
                                       │   - 1 vision shared expert  │
                                       │   - 128 routed experts      │
                                       │     (top-8 per token)       │
                                       │   - separate text / vision  │
                                       │     load-balance biases     │
                                       │  + Engram (text-only        │
                                       │     N-gram memory)          │
                                       └─────────────────────────────┘
```

- **Routed expert count:** 128 full-dimension experts, top-8 per token, modality-independent routing.
- **Shared experts:** two of them — one text-only, one vision-only. Modality tag picks which is active per token.
- **Load balancing:** quantile-balanced routing with *separate* biases for text and vision load statistics.
- **Engram memory:** a text-selective lexical N-gram memory module — activates only for text tokens.
- **Hybrid attention:** three KDA layers for every one DSA layer. DSA is enabled at inference once context exceeds 64K.
- **Latent-MMoE variant** (explored at 8B-A1B scale, not shipped in final): routed experts at half dimension (r=2) and doubled count (128 top-8 → 256 top-16). Final 32B-A4B keeps full-dimension MMoE after a 27% throughput penalty in the Latent-MMoE ablation.

Vision ablation: the team tested an encoder-free native embedder (patch 16, 2×2 merging, depthwise-conv + SwiGLU blocks) but kept the Qwen3-VL ViT in the final model.

---

## Training recipe

### Pre-training

- **15.2T tokens** total.
- **Progressive context curriculum** culminating in a **256K stage**. DSA layers are introduced at that stage, not from scratch.
- **Stage 1** of the 32B-A4B run: up to **4T tokens**. Reported text average rises from 39.22 at 0.34T to 52.57 at 4T.
- **Loss weighting.** Square-root length reweighting with α = 1/2: each supervised token gets weight 1/√n, so a sample of length n contributes √n total weight. In their ablations this moved VL average from 61.81 → 62.54, with grounding +3.93 and long-context average +0.46 — a non-trivial lever for mixed-length multimodal batches.
- **Deterministic blending.** Sample quotas per stage with deterministic mixing across text / vision / code (details not public).

### Context scaling

- 256K pre-training stage introduces DSA for long-context efficiency.
- At inference, DSA switches on at **≥64K**. Below that, the model runs pure KDA.
- Compared to Qwen3.6-35B-A3B's 256K window (achieved via YaRN scaling factor 4), Youtu-VL 2.0 reaches 256K natively through DSA + training-stage context extension — no YaRN at deployment.

### Ablations (sizes used in the report)

- **8B-A1B scale:** 100B + 30B tokens, for MMoE and attention-mix sweeps.
- **Latent-MMoE at 8B-A1B scale:** 200B tokens. Reported +0.21 text / +0.37 VL vs. full-dim baseline but 27% throughput penalty — not adopted.
- **256K-stage ablation:** 100B tokens.

### Post-training

The paper reports evaluation on the **base model** only — no instruction tuning, chat template, or reasoning mode. Comparisons against Qwen3.5 / MiMo-V2.5 are all base-vs-base.

---

## Infrastructure

- **Serving.** SGLang on a single 8-GPU node. BF16 inference. Tensor parallel = 8, expert parallel = 8.
- **DSA serving.** Enabled at ≥64K context tokens.
- **Latency.** P90 over 10 measured single-concurrency requests, 4K context, 256 generated tokens.
  - Text TPOT: ~2.5 ms (Youtu-VL 2.0) vs ~3.3 ms (Qwen3.6-35B-A3B).
  - VL TPOT: ~3.0 ms vs ~3.8 ms.
- **Kernel + comm co-design** flagged as decisive for Latent-MMoE throughput; the full-dim MMoE in the shipped model avoids the 27% penalty.

---

## Key results (base-model)

- **Text (20 benchmarks).** Average 61.96 — third overall. Code average 58.73 (6 benchmarks). MMLU-Pro 72.06. HumanEval+ 71.34. MultiPL-E 70.00.
- **Multimodal (25 benchmarks).** Average 63.16, within 0.61 of Qwen3.5 (63.77) and 0.17 behind MiMo-V2.5 (63.33) — at a fraction of the active-parameter cost.
- **Long context (9 groups up to 256K).** Third overall. Leads Qwen3.5 by **+6.37 points** on average. MRCR v2 at 128K–256K bin: 28.58.
- **Ablation deltas.** Latent-MMoE: +0.21 text / +0.37 VL. Square-root reweighting: +0.73 VL (61.81 → 62.54), grounding +3.93, long-context +0.46.

---

## Why this matters

Multimodal MoEs have mostly handled modality implicitly — experts learn to specialize, if they learn at all, from the token distribution alone. Youtu-VL 2.0 flips that: modality is a first-class tag that drives routing (shared experts), load balancing (separate biases), and memory (Engram is text-only). Combined with a hybrid KDA+DSA backbone that's quiet for short context and sparse at long context, this is one of the cleanest open-architecture multimodal MoE recipes to date.

The result validates several individually-researched threads — sparse / hybrid attention, modality-aware routing, N-gram memory — composed into a single 15.2T-token run. Good template for the next generation of open multimodal MoEs.

---

## Sources

- Paper: Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory — Tencent Youtu team — arXiv:2611.40926 — [AlphaXiv](https://www.alphaxiv.org/abs/2611.40926)
