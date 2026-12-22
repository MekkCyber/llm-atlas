# Weight-Space Programming (WSP)
*Depth — an LM-agent approach to post-training that edits model weights directly, with no gradients.*

**TL;DR:** Weight-space programming (WSP) treats post-training as an agentic coding task: a Codex-style agent reads candidate questions, forms hypotheses about what weights to change, and applies rank-16-LoRA-sized edits under a fixed forward-call budget (~50) — no gradients. Huang et al. (UTS, 2026) evaluate WSP head-to-head against GRPO on five base models and four reasoning benchmarks and show that WSP's strict-accuracy gains are **almost entirely recovered answers** (formerly unparsed, now parseable), not real improvements on reasoning content. Constrained decoding matches WSP's gains at zero training cost. WSP is better described as **format and termination repair** than as a gradient-free substitute for RL.

**Prereqs:** [grpo](grpo.md), [rlvr](rlvr.md), [_rl](_rl.md)
**Related:** [rejection-sampling](rejection-sampling.md), [fine-tuning/README](fine-tuning/README.md)

---

## What it is

A specific agentic post-training protocol:

- **Agent:** a Codex-style coding agent whose actions are edits to a target model's weights.
- **Budget:** a fixed number of model forward calls (50 in the paper).
- **Scope of edits:** rank-16-LoRA-shaped perturbations, applied in whole or in part.
- **No gradients.** The agent chooses edits from forward-call observations alone — a kind of black-box optimization with language-model-authored policies.

The hypothesis being tested is that an LM agent can search weight space more efficiently than SGD for reasoning-style tasks, given a budget low enough to make the comparison meaningful.

## How it works

### The Format–Content Split (FCS)

The paper's methodological contribution. Grade every evaluation answer under two parsers:

- **Strict.** Must emit the exact format the benchmark expects (e.g., `\boxed{...}`).
- **Lenient.** Any format whose answer content matches is accepted.

Any strict-accuracy gain decomposes:

- **Lenient gain** — the answer *content* changed in a way that matters.
- **Recovered-answers gain** — the content was already right, but the parser can now read it.

Reporting both numbers separately disentangles "the model got better at the task" from "the model got better at speaking the benchmark's format."

### The reported comparison

Across 20 settings (5 bases × 4 benchmarks):

| Measure | GRPO improves | WSP improves | WSP beats GRPO |
|---|---|---|---|
| Strict accuracy | 18/20 | 12/20 | 1/20 |
| Lenient accuracy (content-only) | 12/20 | **1/20** | — |

WSP's strict gains come almost entirely from the recovered-answers component. Ablations show **1–2 embedding rows** — the end-of-turn token or answer-tag tokens — explain most of WSP's gain per setting. **Constrained decoding**, which needs no training and no weight changes, matches WSP's gains. WSP edits also transfer across benchmarks less reliably than GRPO adapters.

## Why it matters

- **Falsifies the strong WSP narrative.** The claim that an agent can replace RL for reasoning post-training is not supported on this battery; the story is cleaner once the format component is removed.
- **A useful honest tool for a narrow problem.** WSP is still a reasonable "no-training format repair" — if your real issue is that the model's final answer isn't parseable, WSP or constrained decoding fixes that cheaply.
- **A methodology lesson for the whole field.** Any post-training paper that reports strict accuracy should also report the lenient split. Otherwise it is impossible to tell format repair from capability gain. This is the paper's most portable contribution.

## Gotchas & tricks

- **Strict-accuracy gains on benchmarks with finicky parsers are suspicious.** GSM8K's `\boxed{...}`, MATH's answer fences, and multiple-choice letter extraction are all places where format repair looks like capability gain.
- **Embedding-row-only edits are a common artifact.** If an ablation that zeros every weight except a handful of embedding rows preserves the "gain," the gain is almost certainly not about reasoning.
- **Constrained decoding is the right baseline.** If you consider WSP, compare against constrained decoding; if constrained decoding wins you have a format problem, not a capability problem.
- **Transferability is a useful probe.** A real capability gain transfers to held-out benchmarks that share the capability; a format-repair gain transfers only to benchmarks with the same parser.
- **Budget framing matters.** 50 forward calls is a tiny budget; a positive WSP result there would still be surprising. A fair comparison with GRPO has to control for total compute, not just gradient steps.

## Sources

- Paper: *Can Weight-Space Programming Replace GRPO for LLM Post-Training?* — Huang, Chen, Zhang, Qin, Wang, UT Sydney, 2026 — [arXiv:2612.25872](https://arxiv.org/abs/2612.25872). Introduces the WSP protocol, the Format–Content Split diagnostic, and the embedding-row ablations.
- Related: [grpo](grpo.md), [rlvr](rlvr.md) — the baselines WSP is compared against.
