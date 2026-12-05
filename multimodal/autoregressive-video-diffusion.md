# Autoregressive few-step video diffusion

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A recipe for training a **causal, autoregressive** video-diffusion generator **from scratch** — no bidirectional pretrained teacher. Three ingredients make it work: **teacher-forcing pretraining**, a **Decoupled Muon optimizer** that resolves gradient conflicts between the autoregressive factorization and the diffusion objective, and an **independent KV-cache writer** that keeps streaming inference consistent. Adds **Causal Score Distillation** to reach few-step generation. The 2B T2V variant posts the highest VBench Total among compared multi-step models.

**Prereqs:** [attention](../fundamentals/attention.md), [transformer-block](../architectures/transformer-block.md)
**Related:** [distributional-trajectory-regression](../post-training/fine-tuning/distributional-trajectory-regression.md), [mtp](../pre-training/mtp.md)

---

## What it is

Most few-step video diffusion models today start from a **bidirectional** teacher (full-sequence attention, iterative denoising), then distill it into a few-step student. Bidirectional teachers are strong but don't support streaming: you can't generate frame $t$ before you have planned frames $> t$.

**Autoregressive** video diffusion (ARVD) factors the generation causally — frame $t$ depends only on $1..t-1$. This enables streaming world-model-style generation, controllable game-world rollouts, and interactive agents. The historical problem: ARVD models trained from scratch underperform bidirectional ones.

This paper closes the gap with a from-scratch recipe.

## How it works

Three structural pieces + one distillation step.

### 1. Teacher-forcing pretraining

During pretraining, the model is given ground-truth preceding frames at training time (standard teacher forcing from sequence modeling). This gives dense supervision signal per frame but introduces exposure bias; the next two components address it.

### 2. Decoupled Muon optimizer

The naive gradient of the diffusion loss computed on an autoregressive factorization produces **conflicting update directions** between:
- The diffusion objective (per-frame denoising).
- The autoregressive factorization constraint (frame $t$ must depend only on $< t$).

**Decoupled Muon** applies the Muon optimizer with **separate momenta** for the two gradient components, so one doesn't swamp the other. This is the paper's critical optimizer-level fix; a standard AdamW setup collapses here.

### 3. Independent KV-cache writer

At inference, the model streams: generate frame $t$ → write its KV into the cache → generate frame $t+1$. A naïve implementation reuses the same forward pass for both reading and writing, which couples the generation step to the cache-write path and leaks future-frame information during training. The independent writer path keeps the cache update strictly causal.

### 4. Causal Score Distillation

To reach few-step generation **without a bidirectional teacher**, the authors apply **Causal Score Distillation**: distill a $K$-step student against the ARVD teacher's own scores, using a loss form adapted from standard score distillation but respecting the causal factorization. No bidirectional teacher is needed at any point.

## Why it matters

- **Removes the bidirectional-teacher dependency.** Prior work used a bidirectional model as either a teacher or an initialization; this paper trains ARVD **from scratch** and still beats both bidirectional baselines and two-stage recipes in FVD on UCF-101 I2V.
- **Enables streaming control.** Autoregressive factorization + few-step generation is the natural shape for **world models** and **agent-driven video**: frame $t$ can respond to the latest user or agent input.
- **2B T2V competitive on VBench Total.** Highest among compared multi-step models. The recipe is not just a research point — it's practically useful at this scale.
- **Composable with [DTR](../post-training/fine-tuning/distributional-trajectory-regression.md).** A separately-trained bidirectional teacher distilled with DTR can also provide an ARVD initialization, giving two independent paths to few-step causal video.

## Gotchas & tricks

- **Decoupled Muon is not optional.** Ablations show standard AdamW collapses the autoregressive gradient entirely at this scale.
- **Exposure bias remains.** Teacher-forcing pretraining underestimates compounding error at generation time. The paper mitigates via mid-training rollout exposure; production deployments may need a scheduled sampling phase.
- **KV cache correctness is subtle.** The independent writer path is architectural; implementations that collapse reading and writing into a single transformer forward will silently break causality.
- **FVD vs. VBench.** FVD rewards distribution matching; VBench rewards per-sample quality. The paper reports both; practical choice depends on use case.
- **Streaming inference assumes causal attention masks everywhere.** Dropping in standard full-sequence attention kernels will not preserve ARVD correctness.

## Sources

- Paper: *Native Autoregressive Few-step Video Diffusion Model* — Weiyang Jin, Sijin Chen, Jun-hao Zhuang et al. (HKU MMlab + Joy Future Academy, JD), 2026 — [arXiv:2612.04334](https://arxiv.org/abs/2612.04334).
- Background: *Muon Optimizer* — Jordan et al., 2024 — the base optimizer before decoupling.
- Background: *Score Distillation Sampling* — Poole et al., 2022 — the distillation family Causal Score Distillation adapts.
