# DMTP — MTP-first block drafting

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Block drafting (draft K tokens, verify in one pass) is bottlenecked by **the first drafted token's acceptance probability**: a reject at position 0 wastes the whole block. DMTP splits the drafter — the model's **native multi-token-prediction (MTP) head** produces the first token (tightly calibrated to the main model, since it was trained alongside it), and a **parallel DFlash drafter** fills positions 1…K−1. The combination reports higher accepted length and higher serving throughput than DFlash or native MTP alone on Qwen models.

**Prereqs:** [mtp](../pre-training/mtp.md), [_speculative-decoding](_speculative-decoding.md)
**Related:** [../case-studies/deepseek-v3](../case-studies/deepseek-v3.md)

---

## What it is

A block-drafting scheme for autoregressive LLMs that keeps the MTP head and a parallel drafter *both* in the serving loop, and routes each position in the drafted block to whichever is better-calibrated for it.

The MTP head was trained end-to-end with the base model (shares the embedding and LM head; a single transformer block in DeepSeek-V3-style setups). This makes it calibrated to the main model's output distribution at the next position — exactly what you want for position 0 of a draft, where a reject costs the most.

The DFlash drafter runs K−1 drafting steps *in parallel* using masked attention over the current context plus the already-drafted token at position 0. It is cheaper per position than the MTP head would be at positions 2, 3, …, because it does not need per-step autoregression at drafter cost.

## How it works

### The draft step

```
context  →  MTP head         →  draft token d_0 ~ p_MTP(· | context)
            DFlash (parallel, conditioned on context and d_0)
                             →  draft tokens d_1 … d_{K−1}
```

The MTP head's forward pass reuses the main model's hidden state at the last context position (already computed for the previous verification). DFlash's cost is roughly one extra forward of its own compact drafter.

### The verify step

The main model runs on `context + d_0 + d_1 + … + d_{K−1}` in a single forward pass, producing $p(\cdot \mid \ldots)$ at each position. Acceptance rule (standard): accept the longest prefix where $p \geq q$ at every position (or use rejection sampling with the ratio). On the first reject $i$, keep $d_{0..i-1}$ and resample $d_i$ from $p$.

### Why split the drafter

Position 0 is the critical reject: a wrong $d_0$ loses the whole block. The native MTP head is the drafter most tightly calibrated to $p$ at that position (it was trained to match $p(x_{t+1} \mid x_{\leq t})$ as a byproduct of pretraining, under the same loss). Positions 1…K−1 are cheaper to risk, and a parallel drafter is more efficient at generating them than running the MTP head autoregressively for K steps.

The intuition is that acceptance probability compounds across the block: if $\Pr[\text{accept}_0] = 0.9$ and $\Pr[\text{accept}_i \mid \ldots] = 0.7$, you need a different drafter for each role.

## Why it matters

- **Breaks the first-token ceiling of block drafting.** Prior block drafters drop acceptance rate at position 0 because they drift from $p$. DMTP uses the component most aligned with $p$ *specifically* at position 0.
- **Reuses machinery.** No new training; the MTP head and DFlash drafter already exist. The contribution is the routing.
- **Serving-tier win.** Reported higher accepted length and throughput than either drafter on its own, on Qwen models — exact numbers in the paper's tables.
- **Transfers to any model with a native MTP head.** DeepSeek-V3-style releases and Qwen variants that ship MTP get this for free.

## Gotchas & tricks

- **Only works if the MTP head is actually well-calibrated.** If the head was ablated away before release or trained with a tiny $\lambda$, its distribution drifts from $p$ at position 0 and DMTP degenerates to DFlash alone.
- **DFlash context conditioning on $d_0$ matters.** Feed $d_0$ into the parallel drafter's context; without it, positions 1…K−1 are drafted "in the dark" and acceptance drops.
- **Block length $K$ is a hyperparameter.** Too large and the parallel drafter's tail accuracy falls below the verify-cost break-even. $K=4$ or $K=8$ is typical in the literature.
- **Don't use DMTP without self-consistent sampling temperatures.** The drafter and verifier should sample at the same temperature; mismatched temperatures bias acceptance in both directions.
- **Not an alternative to [mtp](../pre-training/mtp.md).** It's a routing on top of MTP: you still need the head trained in.

## Sources

- Paper: *DMTP: A Better First Token for Block Drafting via MTP* — Shen et al., Qwen / Alibaba, 2026 — arXiv:2611.37561.
- Related: *DeepSeek-V3 Technical Report* — DeepSeek, 2024 — introduces the native MTP head for self-speculative decoding at frontier scale.
