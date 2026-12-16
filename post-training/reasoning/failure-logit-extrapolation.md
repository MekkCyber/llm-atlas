# Failure Logit Extrapolation (FLEx)
*Depth — training-free decoding method that extrapolates away from logits conditioned on prior failures.*

**TL;DR:** Run the model twice at decode time: once on the problem alone, once on the problem plus the model's previous failed attempts and verifier feedback. Subtract the failure-conditioned logits from the clean logits (á la classifier-free guidance), sample from the extrapolated distribution. Combines the diversity of independent sampling with the information content of sequential revision, at zero training cost. **+3.3 solve@8** vs independent sampling, **+11.5 solve@8** vs sequential, across 8 models (4B–235B) on math/coding/IF.

**Prereqs:** [../rejection-sampling.md](../rejection-sampling.md), [long-cot-rl.md](long-cot-rl.md)
**Related:** [mcts.md](mcts.md), [orm.md](orm.md), [../../evaluation/aime.md](../../evaluation/aime.md)

---

## What it is

A test-time search method that treats accumulated failures as an *anti-prompt*. The intuition: when a model has already produced wrong answers A, B, C to a problem, the distribution it would produce conditioned on seeing those failures encodes "what I'd do again if I'm not careful". Sampling *away* from that distribution — rather than from the raw distribution — pushes the next attempt into less-visited, higher-entropy regions where the right answer is more likely to live.

## How it works

Given a prompt `q` and a buffer of prior failed attempts `F = {(a_i, feedback_i)}`:

```
logits_clean   = model(q)                      # no failure context
logits_failure = model(q + render(F))          # failures + verifier feedback in context
logits_flex    = logits_clean + γ · (logits_clean - logits_failure)
next_token     ~ softmax(logits_flex)
```

The guidance scale `γ > 0` controls how aggressively to repel from prior failures. The structure is identical to classifier-free guidance in diffusion — one conditional, one unconditional, extrapolate — but applied to autoregressive LM logits at every decode step.

Important properties:

- **Training-free.** No critic, no reward model to train, no weight update.
- **Buffer grows over attempts.** Each new failed attempt accumulates into `F`, and the next rollout uses a larger anti-prompt.
- **Verifier feedback is in-context.** When the verifier produces a short diagnostic (e.g. "answer A was wrong because unit mismatch"), the diagnostic text is included alongside the failed attempt, giving the anti-prompt more structure.

## Why it matters

Sequential revision baselines (keep rolling out from your last wrong answer) burn diversity: each attempt shares a long failing prefix with the last. Independent sampling (fresh roll from the start) throws away everything you learned. FLEx is the first-class way to combine both: diversity from independent sampling, information from the growing failure buffer. Because the anti-prompt lives in the context window alone, it composes cleanly with any sampler, any verifier, and any model — no retraining required.

Downstream, FLEx trajectories work better as rejection-sampling fodder: at matched token budgets, [rejection-sampling SFT](../rejection-sampling.md) on FLEx rollouts beats SFT on independently-sampled rollouts.

## Gotchas & tricks

- **Context budget.** Many retained failures can exceed context length. Truncate oldest attempts first, keep verifier feedback preferentially over raw CoT.
- **Guidance scale is task-dependent.** Math benchmarks tolerate higher γ (strong repulsion from wrong numerics). Open-ended tasks degrade at high γ (extrapolated logits become incoherent).
- **Needs a cheap verifier.** The whole scheme assumes failure labels are available cheaply. Without a verifier, you have no failure buffer.
- **Works best when attempt budget > 4.** With small `N`, the buffer hasn't grown enough to steer the distribution meaningfully.
- **Failure-conditioned context must *not* be a spoiler.** Including the correct answer accidentally in the failure feedback collapses the method; the anti-prompt would drag away from the right answer.

## Sources

- Paper: *Thanks for Failing: Better Test-Time Search from Wrong Attempts* — Patil, Zhang, Ye, et al. (Meta Superintelligence / UCLA / USC / Cornell / Berkeley), 2026 — [arXiv:2612.21487](https://arxiv.org/abs/2612.21487)
- Related: Classifier-Free Guidance (Ho & Salimans, 2022) — the diffusion-side ancestor of logit extrapolation.
