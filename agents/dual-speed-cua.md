# Dual-Speed Computer-Use Agent (SkyCUA-style)

*Depth — one frozen backbone serves both a fast action-only policy and a slow reasoning policy, coupled by hidden-state distillation.*

**TL;DR:** A Computer-Use Agent that reasons-before-action is accurate but slow — every click waits on a rationale. A dual-speed CUA shares one frozen vision-language backbone between a **fast** policy (direct action prediction, one forward pass) and a **slow** policy (explicit reasoning + action). The fast policy gets a learned *thinking slot* that is distilled from the slow teacher's pre-action hidden state; structured heads emit click coordinates directly, not as decoded tokens. At inference, difficult steps route to the slow policy, which also leaves a short plan that the fast policy reuses for the next few steps.

**Prereqs:** [README.md](./README.md)
**Related:** [../inference/README.md](../inference/README.md) · [../multimodal/README.md](../multimodal/README.md)

---

## What it is

Modern CUAs use a vision-language model to map screenshots to actions. The prevailing pattern is *"think, then act"*: the model emits a rationale, then the action tokens. On reactive tasks (real-time games, drag-to-scrub UIs) the rationale is a pure latency tax.

A dual-speed CUA factors this into two heads on the same frozen backbone:
- **Fast head** — predicts the next action in one forward pass, no rationale, structured output for coordinates.
- **Slow head** — the original think-then-act policy, used for the minority of steps where the fast head is uncertain.

The routing is learned; the two heads share the backbone and share context.

## How it works

Three training ingredients:

1. **Structured action heads.** Clicks, drags, key presses get typed output heads that emit coordinates directly rather than decoded tokens. One forward pass → one action.
2. **Hidden-state distillation.** During training, the slow teacher produces a pre-action hidden state $h^\text{slow}$ that summarises its rationale. The fast policy's *thinking slot* — a small set of learned embedding tokens — is trained to match $h^\text{slow}$ in representation. At inference, the fast head gets the rationale's *benefit* (same pre-action state) without paying its *cost* (decoding rationale tokens).
3. **Fast–slow collaboration.** At inference, hard steps are routed to the slow policy. The slow policy also emits a short plan which is handed to the fast head as context for the next few steps.

## Why it matters

- **Latency win without accuracy loss.** Fast-only CUAs lose multi-step accuracy; slow-only CUAs burn time on easy steps. Dual-speed routing gives the fast path most of the clicks and keeps the slow path for the few that need it.
- **Zero extra parameters for reasoning benefit.** The backbone is frozen; only the heads and the thinking slot are trained — cheap to adopt on top of an existing VLM.
- **Matches the UI distribution.** Reactive tasks and real-time games see the biggest gains; stationary multi-step tasks see smaller but still positive wins.

## Gotchas & tricks

- The thinking slot is a representation, not a text plan — you cannot inspect *what* the fast head is "thinking". That may matter for safety audits.
- Routing thresholds are task-distribution-dependent. The paper tunes them per task suite.
- Distillation target is the slow teacher's *pre-action* hidden state — distilling the full rationale-conditioned state overfits.
- The shared frozen backbone means fast-head improvements are upper-bounded by backbone capacity; you can't fine-tune the heads past what the frozen backbone can represent.

## Sources

- Paper: *SkyCUA: Towards Real-Time Computer-Use Agents* — Guo, Wang, Shi et al., SJTU / Alibaba Accio / EIT Ningbo / CAS, 2026 — [arXiv:2612.48821](https://arxiv.org/abs/2612.48821)
