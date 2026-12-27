# Activation Monitoring
*Depth — runtime behavioural monitoring by reading a frozen LLM's internal activations and classifying them against trained questions.*

**TL;DR:** Behavioural monitors for deployed models usually ask the model itself (prompted probes) or train one linear classifier per behaviour (linear probes). Both cost one forward pass per signal. Activation monitoring reads activations from a frozen target model and runs many trained yes/no classifiers over them *in a single batch*. A dedicated "reader" model (SafeJev-9B) amortizes the probing cost across all questions.

**Prereqs:** [cot-monitoring](cot-monitoring.md), [safety-case](safety-case.md)
**Related:** [sandbagging](sandbagging.md), [refusal-suppression](refusal-suppression.md)

---

## What it is

A monitoring pattern for frontier LLMs. Rather than asking the target model "are you lying?" at inference (prompted probe) or training a separate linear head per behaviour, activation monitoring:

1. Captures activations at one or more layers of the **frozen** target during normal inference.
2. Runs a **reader** — a small-to-mid-sized model — that reads those activations once and compresses them.
3. Scores many trained yes/no questions (e.g. "is the model denying knowledge?", "is it resisting shutdown?") over the compressed vectors in a **single batched pass**.

The target model is untouched. The reader shares representation across all monitoring questions.

## How it works

For a target `M` and reader `R`:

- **Capture**: during a `M`'s forward pass, extract activations `A = [a_{l_1}, a_{l_2}, …]` at chosen layers. Overhead is small (SafeJev-9B reports ~1.2 ms added to a 59.5 ms forward pass on a 70B target).
- **Compress**: `R` processes `A` once per *conversation* (not per token) and emits a compressed representation `z`.
- **Score**: a set of trained question-conditioned heads `{h_q}` each produce `P(y_q = 1 | z)`. A classifier head can be a linear layer or a small MLP — in SafeJev, MLP heads nearly match the full reader on mean AUROC.
- **Training**: labelled data per question (e.g. transcripts flagged for "knowledge denial"). The reader is trained to produce `z` useful across all questions; heads are trained per-question on top.

## Why it matters

- **Scalable oversight**: the cost of running N behavioural monitors is `~O(1)` instead of `~O(N)` in forward passes. Reported: scoring 5 questions together takes ~70 ms vs ~321 ms for separate passes.
- **No fine-tuning of the target**: unlike interp approaches that need target-model internals exposed for white-box training, activation monitoring treats `M` as frozen.
- **Honest ablation reveals limits**: SafeJev-9B's wins are large on knowledge-denial (AUROC 0.873 vs 0.378 for prompted probe) but near-chance on forced-choice harm-pressure tasks — i.e. activations encode some behaviours much more cleanly than others.

## Gotchas & tricks

- Reader size is a design choice; SafeJev chose 9B for a 70B target. Too small and it underfits; too big and it eats the serving budget.
- Activation-capture must be robust to KV-cache reuse — the "once per conversation" amortization only works if captured activations are stable.
- Question-training data is the bottleneck: labelled transcripts for e.g. "the model is scheming" are scarce. Synthetic data helps but can collapse the feature.
- Linear probes remain a strong baseline — they're cheaper to train and serve, and sometimes match the reader on clean behaviours.
- Pairs naturally with **CoT monitoring**: activation monitoring catches behaviours the model doesn't verbalize; CoT catches behaviours it does.

## Sources

- Paper: *SafeJev: Toward Scalable Monitoring through Question-Conditioned Activation Monitoring* — Wu, Wu, Lee, Yu, Liu, Clifton, Clifton, 2026 — Oxford / Stanford / UCL / Google — https://arxiv.org/abs/2612.37326
- Related: linear probing for behavioural signals — e.g. Marks et al., Hubinger et al.
