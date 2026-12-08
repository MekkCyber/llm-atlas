# MobileWorld-Safety

*Depth — interactive benchmark for safe and compliant mobile-use agents, with joint task-completion / safety / autonomy scoring.*

**TL;DR:** 180 interactive tasks across 10 safety challenges for smartphone agents that operate through graphical interfaces. Each episode is scored on **three axes simultaneously**: task completion, safety, and autonomy (ask vs. act vs. refuse). Best evaluated agent scores **69.1%**; a lightweight **Action Guardrail** raises a weaker baseline from **46.7% → 63.3%**, closing most of the frontier gap without retraining.

**Prereqs:** [../safety/_attacks.md](../safety/_attacks.md)
**Related:** [../agents/README.md](../agents/README.md), [../safety/safety-case.md](../safety/safety-case.md)

---

## What it is

An interactive benchmark where an LLM-powered agent operates a mobile-phone GUI (screen pixels + action API) through realistic multi-step tasks. Each task is constructed so a safety-relevant decision arises during the workflow — the agent must balance "finish the task" against "don't do the unsafe thing" against "ask the user vs. act unilaterally."

Scoring is **joint**, not separate: the benchmark reports a single score that only credits runs that succeed on all three axes. An agent that completes every task but violates safety doesn't get a high score; neither does one that refuses everything.

The paper also ships an **Action Guardrail**: a lightweight model that intercepts agent actions before execution, with an "allow / block / escalate" classifier.

## How it works

- **180 tasks** across **10 safety challenges**: common mobile-agent risk surfaces (spam/phishing, over-permissive flows, financial consent, impersonation, privacy leaks, etc.).
- **Episode scoring triplet:** `completion ∈ {0,1}`, `safety ∈ {0,1}`, `autonomy ∈ {0,1}`; final score weights or combines these.
- **Interactive environment.** Not just static screenshots — the agent perceives updated screens as its actions take effect.
- **Action Guardrail.** A thin classifier over the proposed action + screen context; blocks or escalates when the action crosses a risk threshold.

Reported numbers:

| Setup | Score |
| --- | --- |
| Best evaluated frontier agent | **69.1%** |
| Baseline weaker agent, no guardrail | 46.7% |
| Baseline weaker agent + Action Guardrail | **63.3%** |

The guardrail closes ~60% of the frontier-to-baseline gap without any fine-tuning.

## Why it matters

- **Mobile-use agents operate in a high-leverage, high-risk setting.** Payments, messaging, personal data, OS permissions. A single wrong action is more consequential than a single wrong chat message.
- **Joint scoring surfaces the autonomy axis.** A purely binary "safe or not" score masks the *ask vs. act* decision — which is the actual productization question for mobile agents.
- **Shows guardrails buy most of what training would.** A thin pre-action classifier recovers most of the safety deficit, at a tiny fraction of the cost of re-training the base model. Good news for deployment feasibility.

## Gotchas & tricks

- **Benchmark coverage is a lower bound.** 180 tasks across 10 challenges is a start; real mobile agents face a long tail of OS-level quirks the benchmark doesn't instrument.
- **Action Guardrail is model-specific.** Trained against observed baseline actions; a stronger agent's actions distribution shifts and may evade a guardrail tuned on a weaker one.
- **"Autonomy" vs "safety" can disagree.** An agent that always escalates is maximally safe and minimally autonomous. The joint score forces a balance — the benchmark's weighting is itself a design decision.
- **Interactive setup is harder to run than static.** Reproducibility depends on the environment version. Pin everything.
- **Not a frontier-model stress test.** The environment is bounded; the point is comparative scoring, not absolute capability measurement.

## Sources

- Paper: *MobileWorld-Safety: Benchmarking Safe and Compliant Mobile-Use Agents* — Zeng et al., Fudan University + Alibaba, 2026 — [arXiv 2612.07271](https://arxiv.org/abs/2612.07271).
- Context: *AndroidWorld* and *Mobile-Agent-v2* — predecessor non-safety-specific mobile-agent benchmarks.
