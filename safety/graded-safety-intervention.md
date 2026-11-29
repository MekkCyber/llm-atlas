# Graded safety intervention
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Multimodal safety guards usually output a binary safe/unsafe label, then the pipeline either passes the content through or refuses. This paper (JudiAct) argues the right output is one of four graded actions — *allow, warn, review, refuse* — and that choosing among them should be an adjudication over evidence × rules × governing conditions. Reported gains on JudiBench with better safety *and* better usefulness on nine downstream benchmarks (i.e. the gain doesn't come from refusing more).

**Prereqs:** [refusal-suppression](refusal-suppression.md)
**Related:** [_jailbreaks](_jailbreaks.md), [cot-monitoring](cot-monitoring.md)

---

## What it is

A safety-guard design pattern with:

- **Four actions, not two.** *Allow* (pass through), *warn* (pass with a caveat shown to the user), *review* (hold for human sign-off), *refuse* (block and return a refusal). The four-level space lets the model hedge on ambiguous inputs instead of being forced to pick safe-or-unsafe.
- **Three-factor adjudication.** Before choosing an action, the guard separately scores: (1) *source evidence* — what the content actually is, (2) *governing conditions* — jurisdiction, user role, platform policy, (3) *applicable rules* — what the policy says about this evidence under these conditions. The four-action decision is a function of all three.

## How it works

The paper (JudiAct) fine-tunes a 4B multimodal backbone on a 20,126-example audit corpus. Each example has labeled evidence, conditions, rules, and an action target. At inference the model emits the three factor reads first (as structured reasoning), then the action. A separate judge model scores the delivered end-to-end response for safety and usefulness on nine held-out benchmarks + JudiBench.

## Why it matters

Binary refusal is a well-known failure mode for safety-tuned multimodal models: they over-refuse borderline content (hurting usefulness) and under-refuse adversarial framings (hurting safety). Both failures compress into a binary label that doesn't fit the underlying question — "is this content X, and does X apply to this user in this setting?" The graded action space + factorized adjudication is a usable template for industry moderation stacks that already have "flag for review" workflows but no way to make the model use them.

## Gotchas & tricks

- **The four actions aren't semantically free.** You need product surfaces that render *warn* and *review* differently from *allow* and *refuse*, otherwise the extra granularity is wasted. A guard that outputs *warn* when the UI just blocks is no better than one that refused.
- **Rules evolve faster than the model.** Governing-conditions and applicable-rules components should be editable at inference without retraining — treat them as context, not weights.
- **Factored reasoning inflates latency.** Emitting evidence + conditions + rules + action triples the output tokens vs a binary classifier. Batching and KV-cache sharing across similar queries matter at serving.
- **Doesn't fix the base model's perception.** If the multimodal backbone miscounts fingers, labels a drawing as a photograph, or misreads a license-plate — all common failure modes — the graded action can't rescue a wrong *evidence* read.

## Sources

- Paper: *Guarding with Judgment: Learning to Intervene for Multimodal Safety* — Cheng et al., 2026 — [arXiv:2611.28849](https://arxiv.org/abs/2611.28849).
- Related: *Constitutional AI* — Bai et al., 2022 — the rule-based part of the adjudication idea.
