# Retention-Guided Self-Play (RGSP)
*Depth — a recursive self-improvement recipe that keeps a growing bank of solvable reference tasks and uses gradient projection to stop the policy from forgetting principles while chasing new capability.*

**TL;DR:** Recursive self-play (a model generates its own tasks and trains on them) often causes **principle forgetting**: capability on the target metric goes up while the model silently stops respecting tool-call protocols, groundedness, or output format. RGSP fixes this by holding a periodically-refreshed bank of tasks the current solver can already do, adding a reference-based likelihood loss, and projecting out updates that would hurt the bank.

**Prereqs:** [_rl.md](_rl.md), [rejection-sampling.md](rejection-sampling.md)
**Related:** [rlvr.md](rlvr.md), [grpo.md](grpo.md)

---

## What it is

Self-play for LLM post-training typically runs a *Questioner* that proposes tasks and a *Solver* that answers them, with correct answers feeding supervised updates (or an RL reward). The failure mode this paper identifies is subtle: as new tasks arrive, the policy shifts toward capability that pays off on those tasks, at the cost of three measurable principles:

- **Protocol** — adherence to the expected call / tool / schema format.
- **Grounding** — reliance on provided evidence rather than fabrication.
- **Representation** — consistency of how answers are expressed (units, style, layout).

RGSP keeps a *retention bank* of tasks the current Solver has solved. Each training step balances a self-play objective against staying faithful on the bank.

## How it works

Loop (per round):

1. **Questioner generates.** A batch of new candidate tasks.
2. **Solver attempts.** Successes from the batch are routed through standard self-play updates.
3. **Bank refresh.** Tasks in the current bank are re-probed with the current solver; any no longer solved are dropped. Freshly solved candidates from this round are added.
4. **Retention loss.** Reference likelihood loss on the bank — the model must keep the probability mass it currently assigns to good completions on retained tasks.
5. **Gradient projection.** Compute the self-play update $g_{SP}$ and the retention update $g_{R}$. If their inner product is negative (they point against each other), project $g_{SP}$ onto the orthogonal complement of $g_R$: $\tilde g_{SP} = g_{SP} - \frac{\langle g_{SP}, g_R\rangle}{\|g_R\|^2} g_R$. Apply $\tilde g_{SP} + \lambda g_R$.
6. Repeat.

The bank-refresh step is the sleight of hand: as the solver gets better, the bank grows, so retention automatically tracks current ability.

## Why it matters

- Formalises an empirical headache: recursive post-training / RLVR self-improvement loops that pass unit tests can silently break calling conventions and groundedness.
- Reports gains on API-Bank (+4.61 on Qwen), ZebraLogic, MATH, DeepMath with Qwen and Gemma, beating Skill Self-Play across the board, and better per-call protocol adherence on BFCL.
- The retention bank + gradient projection recipe is drop-in for any self-improvement pipeline: RLVR with a verifier, rejection-sampled SFT, DPO on self-generated preferences.

## Gotchas & tricks

- The bank must be refreshed frequently; a stale bank drags the model back toward old-but-worse answers.
- Gradient projection cost scales with `|retention batch|`; a small, carefully-chosen sample of the bank per step is cheaper and almost as effective.
- Pick principles that are **verifiable**. Rely on checkable signals (format match, tool-call schema, citation presence), not soft rubrics the solver can game.
- Not a replacement for a verifier — RGSP preserves principles, it doesn't guarantee correctness.

## Sources

- Paper: *Preserving Task Principles in Recursive Self-Play* — Yu et al., 2026 — [arXiv:2612.14114](https://arxiv.org/abs/2612.14114)
