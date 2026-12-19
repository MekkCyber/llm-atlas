# Generative Verifier
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A **generative** reward / judge model: instead of emitting a scalar, it reads an (often in-progress) solution and outputs a structured verdict — a rationale, a repair-relevant span, and a pass/fail — before any downstream test or ground-truth check. Trained with field-wise supervision so each output field receives its own gradient. Serves as a cheap, dense RL reward signal, especially for code agents where running the actual tests is slow. Introduced in CodeVerifier (2026).

**Prereqs:** [rlvr.md](./rlvr.md), [cot-reward-model.md](./cot-reward-model.md), [_rewards.md](./_rewards.md)
**Related:** [reasoning/prm.md](./reasoning/prm.md), [reasoning/orm.md](./reasoning/orm.md), [grpo.md](./grpo.md)

---

## What it is

A classical reward model outputs a single scalar: good or bad. A generative verifier outputs *why*, *where*, and *how certain*, as text, before passing judgment. Formally, for an in-progress solution $s$ to task $q$:

$$
\mathrm{verifier}(q, s) \mapsto \big(\, \text{rationale}, \; \text{suspect span}, \; \text{verdict} \in \{0,1\} \,\big)
$$

The verdict can substitute for a programmatic verifier where that's expensive (e.g., running a full test suite), or augment it with early-exit signals.

## How it works

### Field-wise policy gradient (RVPG)

A monolithic loss on the entire verifier output ignores the structure. Instead, split the loss across fields:

$$
L = \lambda_r \cdot L_{\mathrm{rationale}} + \lambda_s \cdot L_{\mathrm{span}} + \lambda_v \cdot L_{\mathrm{verdict}}
$$

Each $L_*$ is a policy-gradient loss against *that field's* ground-truth evidence: rationale against a reference explanation extracted from the repair trajectory, span against the lines the eventual repair actually touched, verdict against the final test result. This is the **repair-grounded evidence projection**: supervision is read backwards from what the fix actually was.

### Training data

Pairs of (in-progress code state, final repair + outcome). The verifier is tuned on the *in-progress* snapshot with labels derived from how the solution ended up being fixed — this lets a small verifier learn judgments that would otherwise require running the code.

### Deployment as an RL reward

Replace the slow `reward = run_tests(response)` with `reward = verifier(q, response).verdict` (sometimes mixed with sparse ground-truth checks at the end). The dense, cheap signal shortens the credit-assignment horizon and lets the RL agent abort doomed rollouts early.

## Why it matters

RLVR with programmatic verifiers is accurate but expensive and sparse — one scalar at the end of a long rollout. Generative verifiers close two gaps at once: they're dense (readable at each step) and they're structured (gradient can flow into the rationale, not just the verdict). The CodeVerifier result that a **9B verifier surpasses its 397B teacher** suggests the right training recipe is more important than scale for this class of models.

If generative verifiers hold up, they become the default RM template across any domain where "ground truth is executable but expensive."

## Gotchas & tricks

- **Reward hacking is still possible.** The verifier can be fooled by code that *looks* correct in its rationale/span fields; adversarial evals matter.
- **Hallucinated spans** ruin the RL signal. Train with span-faithfulness checks against the repair trajectory.
- **Verdict-only usage is weaker than it looks.** Discarding the rationale and span at inference throws away most of what the field-wise supervision bought you — keep the full output for downstream CoT-monitoring.
- **Teacher-weaker-than-student** is possible when the teacher is only used for distilled seed data; the field-wise gradient then matters more than the teacher quality.

## Sources

- Paper: *Generative Verification of Evolving Code States for Early Feedback and RL Rewards* — Ma, Zhang, Wang, et al., NTU / XJTU, 2026 — [arXiv:2612.29253](https://arxiv.org/abs/2612.29253).
