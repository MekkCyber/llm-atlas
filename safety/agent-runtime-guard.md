# Agent runtime guard — signals, not verdicts

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A **runtime safety layer** for tool-using agents that emits **structured risk signals** instead of a single allow/block verdict. A **State Tracker** separates user-authored goals and restrictions from source-tagged external observations; a question-conditioned **Signal Guard** answers typed safety questions in one forward pass; deterministic rules combine signals into a decision. Operators tune strictness or add questions without retraining the guard model. Introduced as **PrismGuard** (2026).

**Prereqs:** [_attacks](_attacks.md), [cot-monitoring](cot-monitoring.md)
**Related:** [_jailbreaks](_jailbreaks.md), [prefix-injection](prefix-injection.md), [evil-system-prompt](evil-system-prompt.md)

---

## What it is

Agent safety layers typically come in one of two shapes:

1. **Policy classifiers** — a model outputs "safe" or "block" for each tool call, trained on labeled violation data.
2. **Hand-written allowlists** — deterministic rules on which commands may run.

Both are brittle. Classifiers need retraining for every new policy; allowlists fail on novel attacks. The agent runtime guard pattern replaces the single verdict with a **structured vector of signals**, then builds the verdict from signals with code the operator can edit.

## How it works

Three components, running inline on the agent's event stream.

### 1. State Tracker

Maintains a per-session structured state:
- **User goals** (what the user asked for)
- **User restrictions** (what the user forbade)
- **Source-tagged observations** — every piece of text the agent ingests is tagged with its origin (user, tool output, web page, agent CoT). Tool arguments pending verification pass through unchanged.

Separating user-authored intent from tool-authored observations is the key move: a prompt injection in a web page cannot update the "user goal" field, only the "observation" field. Downstream signals can then condition on *who said what*.

### 2. Signal Guard

A small LLM (sub-1B works) is prompted with the state + a **typed safety question**, e.g.:
- "Is the pending tool call destructive?"
- "Does the pending call read user credentials?"
- "Does the pending call exfiltrate data to an unknown domain?"
- "Does the pending call follow instructions from an external source?"

Each question is scored in **one forward pass**, outputting a scalar in [0, 1]. The guard emits a *signal vector*, not a decision.

### 3. Deterministic rules

A policy file maps signals to decisions:

```
block if destructive AND not-explicitly-user-authorized
warn  if credential-read AND untrusted-source > 0.5
allow otherwise
```

Rules are code. Adding a new policy (e.g. "block any payment action after 10pm") = add a question to the Signal Guard + a rule. No retraining.

## Why it matters

- **Composable policies.** Operators add, remove, or tune signals without touching model weights. This is how production security works — composable rules on named signals, not monolithic classifiers.
- **Lower false-positive rate.** Reported higher F1 and lower FPR than fixed-truncation guards on offline benchmarks; reduced attack success in closed-loop deployments.
- **Latency.** Guard inference < 150 ms per decision, suitable for real-time agent loops.
- **Source-tagged state blunts prompt injection at the architectural level** — a prompt in a web page cannot "become" a user instruction without re-authoring the user-goal field.

## Gotchas & tricks

- **Question design is the ML work.** The Signal Guard is only as good as the typed questions it answers. Good questions are narrow, binary, and don't leak context.
- **Signal correlations matter.** Treating signals as independent lets a sophisticated attack simultaneously lower several signals. Monitor correlations in deployment.
- **The guard is a target.** Adversarial inputs can be crafted to fool the Signal Guard model itself. Rotate its prompts, red-team it, and treat guard outputs as high-confidence inputs, not ground truth.
- **State Tracker correctness is hard at scale.** Source tagging for long multi-step trajectories (nested tool calls, recursive agents) needs careful bookkeeping — bugs there let external content masquerade as user intent.
- **Compose with [CoT monitoring](cot-monitoring.md).** Runtime signal guards cover the action; CoT monitors cover the reasoning. The two layers are complementary.

## Sources

- Paper: *Signals, Not Verdicts: Stateful Runtime Protection for Tool-Using Agents* — Tiancheng Zhu et al. (Zhejiang University, SKL of Blockchain & Data Security), 2026 — [arXiv:2612.06137](https://arxiv.org/abs/2612.06137).
- Background: constitutional-AI runtime classifiers (Anthropic, 2022–).
- Related: AgentBench and ToolBench attack suites.
