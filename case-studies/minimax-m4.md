# Case Study: MiniMax-M4

*An open-weight, natively multimodal 2.74T / 66B-active MoE with a 1M-token context, trained and served on Ascend 950DT hardware. The report's interesting parts are two systems moves that reshape the memory/compute profile — MSA2 sparse attention with SSD-backed KV cache (MFlashKV) — and a post-training recipe that scales out 28 domain-specialized RL experts and consolidates them via multi-teacher on-policy distillation (MOPD).*

**Related concepts:** [msa2](../architectures/msa2.md) · [mflashkv](../inference/mflashkv.md) · [mla](../architectures/mla.md) · [deepseek-moe](../architectures/deepseek-moe.md) · [aux-loss-free-balancing](../architectures/aux-loss-free-balancing.md) · [qk-norm](../architectures/qk-norm.md) · [fp8-training](../pre-training/fp8-training.md) · [dualpipe](../systems/dualpipe.md) · [grpo](../post-training/grpo.md) · [rlvr](../post-training/rlvr.md) · [mtp](../pre-training/mtp.md)

---

## What this is

MiniMax-M4, released December 2026 by MiniMax. A natively multimodal decoder-only mixture-of-experts transformer: **2.74T total parameters, 66B active per token**, **1M-token context window**, trained end to end on Ascend 950DT accelerators (not NVIDIA). Lead author Alan Shen with 358 other contributors.

The report matters for three reasons. First, it operationalizes a **hardware-aware co-design** approach on a non-NVIDIA accelerator at frontier scale — the Ascend 950DT has roughly half the HBM bandwidth and ~13% of the FP4 compute of a GB300, and MiniMax-M4 still serves at 1,589 tokens/s per chip at 100 tokens/s per user, matched to GB300 peers. Second, **MiniMax Sparse Attention 2 (MSA2) + MFlashKV** push context to 1M tokens with runtime KV caches offloaded to SSDs — a structurally different memory story from MLA/GQA KV-cache compression. Third, the **"scale-out-then-scale-in" RL** approach trains 28 domain experts in parallel and merges them into one model via **MOPD** (multi-teacher on-policy distillation), avoiding the usual specialist-vs-generalist trade-off.

---

## Architecture at a glance

```
68 transformer layers
  ├─ first 4:   dense attention + dense FFN
  └─ layers 5–68: MSA2 attention + MoE FFN

d_model       = 7168
heads         = 128 query heads, 1 KV head, d_head = 256
RoPE slice    = 64 of the 256 head dims

MSA2 sparse selection
  block size    = 16 tokens
  retrieved     = 2,048 tokens per query (128 top-k blocks × 16)
  index branch  = 16 query heads, 1 key head, d_head = 128, keys 4× compressed
  lookahead     = block selection for layer n is computed at layer n−2

MoE per layer (layers 5–68)
  1 shared expert + 384 routed experts
  top-4 routed + 1 shared activated per token
  FFN intermediate dim = 5120

+ DSpark: 5-layer dense draft model (replaces MTP for speculative decoding)
+ Vision encoder: ~631M ViT-H, 3D RoPE, 2×2 spatial merging

Optimizer:     Muon (not AdamW)
Normalization: per-head QK-Norm
Quantization:  routed experts FP4 (block-scaled), attention FP8 E4M3
```

---

## Training recipe

### Pre-training

- Multimodal corpus (tokens / mix proportions not detailed in the public text).
- **Sparse attention from scratch** at 24K sequence length — MSA2 is active during pre-training, not retrofitted.
- Peak LR 2×10⁻⁴, weight decay 0.1; the ViT's LR is 0.1× the LLM's.
- Muon optimizer with per-head QK-Norm.

### Mid-training (three stages)

1. **Context extend to 192K** + inject agentic trajectories into the mixture.
2. **Context extend to 1M**. QAT (routed-experts FP4, attention FP8 E4M3) starts here.
3. **SFT on a trajectory-dominated mixture** — final mid-training stage before RL.

Mid-training uses ~20% of the pre-training compute budget.

### Post-training: scale-out-then-scale-in RL

- **28 domain-specialized RL experts trained in parallel:** Coding 9, Terminal Use & Agent 6, Computer Use 4, Design & Artifacts 2, Science 2, Cybersecurity 1, Finance 2, Other 2.
- Reward sources per domain include **outcome rewards**, **joint reasoning / turn penalties**, and **behavioral penalties with context management**.
- **MOPD consolidation.** The 28 experts are teachers; one unified student is trained on its own rollouts under full-vocabulary reverse KL to the teachers, with uniform-across-domains sampling.

Post-training (RL + MOPD) uses ~21% of the pre-training compute budget.

---

## Key innovations

### MiniMax Sparse Attention 2 (MSA2)

Two-branch attention: a cheap **index branch** picks top-$k$ 16-token blocks of causal context; the **main branch** runs exact softmax attention only over the selected tokens (2,048 per query). See [msa2](../architectures/msa2.md). The index for layer $n$ is computed at layer $n-2$ (two-layer lookahead), hiding its latency behind the main-branch compute. MSA2 is used from pre-training, not just at long-context mid-training.

### MFlashKV — SSD-backed KV cache

With a 1M context, in-HBM KV caches would dominate memory even with MSA2's selection. **MFlashKV offloads runtime KV caches to SSDs**, paged in 4 KiB units, and prefetches the selected blocks asynchronously ahead of the main branch. See [mflashkv](../inference/mflashkv.md). Enables 1M context at Ascend 950DT HBM capacity (0.50× GB300's HBM).

### DSpark — dense draft model for speculative decoding

Replaces MTP with a small **5-layer dense draft model** attached to the main model. Drafts multiple tokens; the main model verifies in one pass. Dense draft (rather than embedded MTP head) gives more flexibility in training signal and separation from the main model's weight updates.

### Hardware co-design on Ascend 950DT

- **MSA2 kernel** with speculative online softmax ≈ 10% faster.
- **Standalone indexer** on a reserved stream ≈ 10% lower end-to-end latency at < 2% throughput loss.
- **Fused TP GEMMs** ≈ 8% lower end-to-end latency.
- **Power-aware tuning** ≈ 6% lower multi-layer prefill latency; naïve power-limiting approaches increased kernel latency by 60–150%.
- **Megakernel decoding**: eight-way tensor parallelism; a 68-layer decode step is 136 kernels.

### Scale-out-then-scale-in with MOPD

Rather than training one generalist RL policy, train **28 domain experts in parallel** across clusters, then **distill them into a single unified model** via multi-teacher on-policy distillation. The merge step runs on student rollouts under full-vocabulary reverse KL. Avoids the specialist/generalist trade-off and keeps per-expert RL compute manageable.

---

## Evaluation snapshot

The paper reports results across a wide **agentic + coding benchmark portfolio**:

- Coding / terminal agents: **DeepSWE v1.1, ProgramBench, Vibe Code Bench, Code Arena, AutomationBench**.
- Computer use / OS: **OSWorld v2.1, Terminal Bench Science**.
- Science / infra: **RSI-Infra Bench, Posttrain Bench v1.2**.
- Finance: **Finance Agent v2, Banker Tool Bench, Tax Agent Bench**.
- Design / artifacts: **Design Arena**.
- Open-ended: **Agent Arena, YC-Bench, FrontierCode-AA 2.0**.

Figure 1 summarizes MiniMax-M4 as a new open-weight state of the art across six agentic benchmarks. The abstract explicitly frames the model as "competitive with closed frontier models on long-horizon coding and agentic tasks". Per-benchmark numbers are in the paper's figures and tables, which are not transcribed here.

Reported serving figure: **1,589 tokens/s per chip at 100 tokens/s per user** on Ascend 950DT (matched to GB300 peers despite 0.5× HBM capacity, 0.5× HBM bandwidth, and 0.13× FP4 compute).

Figure 16 (joint reasoning / turn penalties) shows **~20% fewer total response tokens** at comparable pass rates and **~80% of the output length** at each effort level on DeepSWE v1.1 — i.e. the penalty design actively compresses CoT without regressing accuracy.

---

## Key takeaways

1. **Sparse attention + SSD KV offload is a different memory story than MLA.** MLA shrinks the per-token cache; MSA2 + MFlashKV selects what to attend to and pushes the rest off-HBM. Complementary primitives with different scaling properties — MSA2 wins at very long context, MLA wins at per-token density.
2. **Hardware co-design is possible outside NVIDIA.** MiniMax-M4 trains and serves at frontier scale on Ascend 950DT; the engineering cost shows up as MSA2 kernels, standalone indexers, megakernel decoding, and power-aware tuning rather than architecture-only tricks.
3. **"Scale-out-then-scale-in" is a scaling template for post-training.** Splitting RL across 28 domain experts and consolidating via MOPD looks like the right factor for a 2.74T model — each expert sees enough per-domain budget, consolidation is a well-posed distillation problem.
4. **Dense draft models (DSpark) return.** The 5-layer dense draft is a design choice away from MTP's shared head; the extra training freedom seems worth the parameters at this scale.
5. **FP4 experts + FP8 attention is becoming default.** QAT from mid-training onward; routed experts in block-scaled FP4, attention in FP8 E4M3. Expect this precision stack to show up elsewhere.
6. **Context-length tier is 1M.** With MSA2 + MFlashKV, 1M is served with real latency targets rather than demo-only.

---

## What's still opaque

- **Specific benchmark numbers** are in figures that the public HTML truncates; readers will need the PDF for score tables.
- **Pre-training token count and data-mix proportions** are not disclosed in the public abstract text.
- **Cluster size / chip count** for training are not disclosed.
- **RL algorithm name.** The paper describes rewards and schedules but does not name the policy-optimization algorithm in the visible text; GRPO or a close variant is plausible.
- **MFlashKV eviction policy** is described at a high level (block prefetch, 4 KiB pages) but detailed replacement policy and failure modes are not covered in the visible text.
- **Safety and refusal training** are mentioned briefly; no quantitative safety eval in the visible text.

---

*Pairs well with:* [deepseek-v3](deepseek-v3.md) for an MLA-based MoE contrast on NVIDIA hardware; [kimi-k1-5](kimi-k1-5.md) for the reasoning-RL recipe at a different scale.
