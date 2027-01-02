# Fast-Slow Agent Routing
*Depth — pairing a frontier VLM (System 2) with a fast action policy (System 1) via a learnable wrapper that decides, per step, which one to call.*

**TL;DR:** **Fast-slow agent routing** composes a big, expensive reasoner and a small, cheap actor into one agent, with a **learnable wrapper** that decides when to escalate. Reflex-RUA (2027) implements the wrapper as two lightweight VLMs — an advisor (should we call System 2?) and a judge (was the last step correct?) — and trains them with **offline recursive co-evolution** against the action policy. Shipped in Turbo (accuracy-first) and Flash (cost-first) modes on robot-use tasks.

**Prereqs:** [README.md](./README.md)
**Related:** [post-training/_rl.md](../post-training/_rl.md)

---

## What it is

A mixture-of-policies pattern where the "policy" dimension is speed/cost rather than skill. System 1 handles the bulk of routine steps (low latency, low token cost); System 2 is reserved for decisions the advisor flags as hard. A post-hoc judge catches mistakes the advisor let through.

## How it works

- **Advisor VLM** reads the current observation and a short history, and outputs a routing decision: "System 1 is enough" vs. "escalate to System 2." Small enough to run every step.
- **Judge VLM** looks at the executed step and decides if it was correct; a failed judge triggers escalation-and-retry.
- **Offline recursive co-evolution**: advisor and judge are trained against traces from the deployed action policy, then the policy is retrained against the new router, iteratively. Each round shifts the System-1/System-2 boundary as the small models absorb more cases.
- **Two deployment modes**: Turbo tunes thresholds for peak accuracy (more System-2 calls); Flash tunes them for minimum cost.

## Why it matters

Deployment cost of VLM-driven agents is dominated by a minority of hard steps. Routing flattens that cost by keeping a cheap actor in the critical path, and co-evolution lets the small models absorb cases the big one used to own. The pattern generalizes beyond robotics — any agent with a big/small-model split can reuse it.

## Gotchas & tricks

- Advisor calibration is the main failure point: over-escalate and you pay System-2 cost everywhere; under-escalate and accuracy drops. Offline co-evolution helps, but drift after distribution shift can silently flip the balance.
- Judge/advisor can share blind spots — test with held-out adversarial traces.
- Turbo/Flash modes share weights but differ only in routing thresholds; gives a single artifact, two operating points.

## Sources

- Reflex-RUA: Fast and Cost-Effective Robot Use Agents via Co-Evolved Wrappers and Mixture-of-Policies — Lin, Wu, Yan, Ni, et al. (MMLab CUHK / SJTU / PKU / ACE), 2027 — [arXiv:2612.47935](https://arxiv.org/abs/2612.47935)
