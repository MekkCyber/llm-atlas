# Case Study: INTELLECT-4

*A 284B-total / 13B-active MoE post-trained from DeepSeek-V4-Flash-Base inside its own agent harness. Prime Intellect open-source the weights plus the full stack — `prime-rl`, `verifiers`, `prime-agent`, Prime Sandboxes, Data Factory — and argue that frontier agentic performance only emerges when data, environments, harness, and RL infrastructure are co-designed.*

**Related concepts:** [recursive-language-model](../architectures/recursive-language-model.md) · [icepop](../post-training/icepop.md) · [mega-moe-llep](../systems/mega-moe-llep.md) · [bidirectional-kv-transfer](../inference/bidirectional-kv-transfer.md) · [dspark](../inference/dspark.md) · [r3-router-replay](../systems/r3-router-replay.md) · [context-compaction](../agents/context-compaction.md) · [renderer-isolation](../safety/renderer-isolation.md) · [mla](../architectures/mla.md) · [grpo](../post-training/grpo.md) · [rlvr](../post-training/rlvr.md) · [fp8-training](../pre-training/fp8-training.md) · [dualpipe](../systems/dualpipe.md) · [partial-rollouts](../systems/partial-rollouts.md) · [deepseek-v3 case study](deepseek-v3.md)

---

## What this is

INTELLECT-4, released December 2026 by Prime Intellect. A 284B-total / 13B-active mixture-of-experts model, 43 layers, 1M-token context, with three reasoning efforts (low / high / max). Post-trained from `DeepSeek-V4-Flash-Base` with one unified stack that co-designs: data generation, SFT, asynchronous RL, and evaluation inside the production agent harness (`prime-agent`). Trained on 456 B200 GPUs over 9.5 days (RL alone).

The paper's thesis: open-weight models have lagged on long-horizon agentic benchmarks not because of model capacity but because evaluation harnesses, RL infrastructure, and training-time environments drift apart from each other. INTELLECT-4 treats "(model, harness, environments, RL stack)" as a single unit and trains the four together.

---

## The RLM (Recursive Language Model) paradigm

INTELLECT-4 is trained to act as a **recursive language model (RLM)**: an agent that writes Python code in a persistent kernel, calls tools from code, compacts its context when near the window limit, and delegates subtasks to sub-agents. This is the prime-agent harness during inference and its training counterpart `nano-rlm` during data generation.

Primitives the model is trained to use natively:

- `python_exec(code)` — persistent Python kernel across steps; state carries over.
- `spawn_sub_agent(task)` — recursive call: a sub-agent gets its own context and returns a result.
- `context_compact()` — summarize the conversation and continue in a fresh window; the kernel and background work stay alive.
- Tools-as-Python: external tools are called from code rather than through a schema-strict JSON tool-call interface.

This tight coupling between model and harness is what Phase 3's depth files enumerate. See [recursive-language-model](../architectures/recursive-language-model.md) and [context-compaction](../agents/context-compaction.md).

---

## Architecture at a glance

```
43 transformer layers, Mixture-of-Experts (inherited from DeepSeek-V4-Flash-Base)
  context window    = 1,048,576 tokens
  total params      = 284B
  active params     = 13B / token
  reasoning efforts = low / high / max

  attention         = MLA (DeepSeek lineage)
  MoE               = DeepSeek-V4-Flash-Base expert layout; full checkpointing on all 43 layers
```

Exact hidden dim, head count, and expert count follow DeepSeek-V4-Flash-Base; the paper does not restate them in the sections surfaced here.

---

## Post-training

### SFT (supervised fine-tuning)

- **Dataset**: 5,257,333 sequences across 202 tasksets and 375 `{taskset, harness, effort}` subsets.
- **Tokens**: 74.0B total, of which 35.5B are *trainable* assistant tokens (packed with 512k sequence length, each visited once per epoch).
- **Domain mix**: software engineering 45.5%, search 27.8%.
- **Precision**: MXFP8 quantization-aware training — forward pass in MXFP8, backward in BF16, stochastic rounding for weights. See [fp8-training](../pre-training/fp8-training.md).
- **Source of trajectories**: permissive open-weight teacher models run in `nano-rlm` (SFT-time analog of prime-agent), then filtered by the Data Factory.

The **Data Factory** is an automated pipeline that builds tasks, calibrates difficulty, and filters traces; it is the data-generation arm of the "unified stack" argument.

### Asynchronous RL

The headline training stage.

```
1,130 steps, 9.5 days, 456 B200 GPUs
  rollouts:           > 5M total, 0.6T tokens, > 20k rollouts in flight
  verifiable tasks:   ~21,400
  batch:              2,048–4,096 rollouts (4,096 for most of the run)
  grouping:           16 or 32 per group (for group-relative advantages)
  optimizer:          Muon, lr = 2e-6
  loss:               IcePop with exact score centering
  staleness policy:   drop rollouts dispatched > 64 steps earlier
  stability:          trainer–sampler mismatch KL < 0.0070 over 1000+ steps
  failed compaction:  rollout ends with reward -1
```

- **IcePop** replaces GRPO's group-mean baseline with **exact score centering**: the trainer needs the exact sampled token set and log-probabilities (captured via sampling-support capture, below) to compute importance ratios and center group scores. See [icepop](../post-training/icepop.md).
- **R3 (router replay)**: the sampler records which MoE experts were routed to during rollout and the trainer replays the routes; this cuts train/infer mismatch KL by 60% at a cost of 2% output throughput and <1% decode throughput (routes live in the KV cache). See [r3-router-replay](../systems/r3-router-replay.md).
- **Length penalty weights are live-controllable** through the control API — training recipe can be adjusted mid-run.

For base concepts see [grpo](../post-training/grpo.md), [rlvr](../post-training/rlvr.md), [partial-rollouts](../systems/partial-rollouts.md).

---

## Training infrastructure

### GPU layout

```
456 B200 total, split as:
   264 inference GPUs   = 13 prefill nodes + 20 decode nodes  (vLLM 0.34)
   192 trainer GPUs     = 24 nodes  (FSDP2 + HSDP across 8-node islands)
                          + 8-way expert parallelism + 8-way context parallelism inside each node
```

### Peak throughput / memory

- Peak per-GPU memory: **~152 GiB**.
- Trainer MFU: **22.5%** against the dense BF16 peak (including attention FLOPs).
- Weight sync (RL): NCCL broadcast, **~43 s** per sync.

### Key kernels / tricks

- **Mega MoE with LLEP** (least-loaded expert parallelism) — a persistent kernel that fuses dispatch, expert GEMMs, and combine, in MXFP8 for both forward and backward. LLEP rebalances work across ranks *inside* the kernel; up to 5.3× faster than Mega MoE under extreme imbalance and 1.22× average speedup on DeepSeek-V4-Flash traffic on Blackwell. See [mega-moe-llep](../systems/mega-moe-llep.md).
- **Bidirectional KV transfer**: prefill reads the previous turn's KV cache back from decode, so it computes only the new tokens. About **99% of prompt tokens are reused across turns**. Extended to speculative decoding so only accepted-token KV is reused. See [bidirectional-kv-transfer](../inference/bidirectional-kv-transfer.md).
- **DSpark drafter**: speculative-decoding drafter trained on a mix of SFT data and early rollouts; 3 draft tokens per step, average acceptance length ~2.38, **+19% throughput**. Truncated sampling raises acceptance by 12% for a 6% net output gain. See [dspark](../inference/dspark.md).
- **Sampling-support capture**: sampling uses top-p 0.99 and keeps at most 512 tokens per position with top-k. The trainer uses the captured support to compute importance ratios exactly. Costs ~2% output throughput.
- **Renderer** (token-level serialization): separates agent output from environment observations. Only the renderer can emit structural tokens; all tool-output content is encoded as plain text, so a literal tag inside a tool output never becomes a control token. Prompt-injection defense. See [renderer-isolation](../safety/renderer-isolation.md).
- **Prime Sandboxes**: microVM sandboxes supporting checkpoint and resume — load-bearing for long-horizon rollouts.

---

## Evaluation

### Headline (INTELLECT-4 vs DeepSeek-V4-Flash-0731)

| Benchmark | INTELLECT-4 | V4-Flash-0731 |
| --- | --- | --- |
| SWE-sweep | **2.35%** | 0.47% |
| ProgramBench | **16.5%** | 6.5% |
| AutomationBench v1.0.6 | **74.5%** | 65.3% |
| APEX-Agents 1.1 | **64.3%** | 55.3% |
| HLE-Diamond | **68.3%** | 63.9% |
| PI-OfficeQA v2 | **76.3** | 70.8 |
| GDP.pdf 1.0 | **16.3** | 11.0 |
| DeepSWE 1.1 | **58.0** | 54.4 |

- **Mean** across 14 agentic suites: **54.3%** vs 48.0%.
- Beats V4-Flash-0731 on **13 of 14** suites.
- Ranks **first** among six evaluated open-weight models overall and on 7 of the 14 individual suites.
- Defines the overall **score-vs-inference-cost Pareto frontier**.

### Cross-harness evaluation

With fixed INTELLECT-4 weights evaluated across different harnesses, running natively in `prime-agent` gives the best pass-rate-vs-cost frontier — direct evidence for the "co-train model + harness" thesis. External harnesses lose, even at matched token budget.

---

## Key takeaways

1. **Co-training model + harness is the thesis.** INTELLECT-4 isn't just a model; it's a model trained inside its production harness. Cross-harness evaluation shows that at fixed weights, the native harness wins — the training process encoded harness assumptions into the model.
2. **Open-source the whole stack, not just weights.** `prime-rl`, `verifiers`, `prime-agent`, Prime Sandboxes, Data Factory, DSpark, Mega MoE/LLEP, bidirectional KV transfer, Renderer, R3 — the paper argues that open weights without the open stack is a leaky abstraction for agentic models.
3. **IcePop ≠ GRPO.** Exact score centering (via sampling-support capture) replaces group-mean baselines; it needs the trainer to see the exact sampling distribution, which requires specific sampler instrumentation. A reusable idea for off-policy drift in asynchronous RL.
4. **R3 / router replay cuts train/infer mismatch by 60%.** MoE routing is a hidden source of KL between sampler and trainer. Recording and replaying routes closes most of that gap at ~1% throughput cost.
5. **The RLM paradigm.** Training the model to treat Python-as-a-tool, subagent-spawning, and context-compaction as first-class native actions — not scaffold-added — is the architecture-level step away from JSON-schema tool calling.
6. **Mega MoE / LLEP.** The fused persistent MoE kernel with least-loaded expert parallelism is a general infra win, applicable beyond this model.
7. **Bidirectional KV transfer** is a straightforward inference trick that saves ~99% of prefill compute on multi-turn agents — large underused optimization for anyone running long-context agents.
8. **Renderer-as-safety.** Separating agent and environment text at the token level is a cheap, structural prompt-injection defense.

---

## What's still opaque

- **Hidden dim, head count, expert count** — inherited from DeepSeek-V4-Flash-Base but not restated in the sections surfaced here.
- **IcePop derivation** — the exact loss definition and relation to GRPO/PPO/GSPO are in sections not surfaced in the initial excerpt.
- **Full benchmark table** (Table 6) — only partial scores for 8 of 14 suites were recoverable from the introduction and figures.
- **Compute cost** of SFT stage (RL stage is disclosed at 9.5 days × 456 B200).
- **Base model details** of DeepSeek-V4-Flash-Base — this case study assumes the architecture lineage from the DeepSeek-V3/V4 series but V4-Flash's specific design is a separate paper.

---

*Pairs well with:* the [DeepSeek-V3 case study](deepseek-v3.md) for the architectural lineage of the base model, and the [DeepSeek-R1 case study](deepseek-r1.md) for the prior generation's long-CoT RL pipeline that INTELLECT-4's agentic RL extends.
