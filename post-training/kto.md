# KTO — Kahneman–Tversky Optimization

*Depth — preference optimization from single-sign feedback (👍 / 👎), without pairwise labels.*

**TL;DR:** [DPO](dpo.md) needs **pairwise** preferences $(y_w, y_l)$ per prompt — expensive and brittle to collect, especially for long trajectories. **KTO** trains from **single-sign** feedback: each $(prompt, response)$ is independently marked good or bad. The objective borrows from prospect theory — asymmetric gains/losses around a reference point — and lets the policy learn from unpaired examples. Pivotal when pairs are infeasible: deep-search agents, call logs, thumbs-up/thumbs-down telemetry.

**Prereqs:** [_post-training](_post-training.md), [_rl](_rl.md), [dpo](dpo.md)
**Related:** [grpo](grpo.md), [rlvr](rlvr.md), [_rewards](_rewards.md)

---

## What it is

A preference-training algorithm that uses only **sign-level feedback per response** — $y$ is "desirable" (1) or "undesirable" (0) — no requirement that desirable and undesirable share the same prompt. The objective is derived from the **Kahneman–Tversky value function** used in prospect theory: asymmetric response to gains and losses relative to a reference level $z_0$.

Why this is useful: pairwise preference collection is the rate-limiting step in modern post-training. For long agentic trajectories, asking a human which of two trajectories is "preferred" is often meaningless (they differ on many axes); asking "was this one good?" is answerable. KTO turns that weaker signal into a usable gradient.

## How it works

### Setup

Given:
- Policy $\pi_\theta$, reference $\pi_{\text{ref}}$ (SFT checkpoint).
- Data $\mathcal{D} = \{(x_i, y_i, s_i)\}$ with $s_i \in \{+1, -1\}$ ("desirable" or "undesirable").
- A **reference level** $z_0$: the expected log-ratio under $\pi_\theta$ vs. $\pi_{\text{ref}}$ over a reference batch.

Compute the per-sample log-ratio:

$$
r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}
$$

### The objective

For a desirable sample:

$$
L^+ = \lambda_D \cdot \big(1 - \sigma(\,r_\theta(x, y) - z_0\,)\big)
$$

For an undesirable sample:

$$
L^- = \lambda_U \cdot \big(1 - \sigma(\,z_0 - r_\theta(x, y)\,)\big)
$$

$\sigma$ is the sigmoid. $\lambda_D, \lambda_U$ are asymmetric weights (prospect theory: losses weigh more than gains, so $\lambda_U > \lambda_D$ is typical).

$z_0$ is estimated online as the mean log-ratio over a batch of KL-neutral samples (or sometimes a running estimate), to keep the policy from drifting uniformly up or down.

### Why this works without pairs

The sigmoid-of-difference form resembles the DPO loss on *one side*: for a desirable example, push $r_\theta$ above $z_0$; for an undesirable one, push it below. Pairing is not required because the reference $z_0$ plays the role of the opposite member of a pair — "above the policy's own current average" is the gain, "below it" is the loss.

The prospect-theory framing (asymmetric $\lambda_D \neq \lambda_U$) matters: unpaired data is noisier, and over-penalizing the policy for undesirable examples prevents it from collapsing to a safe middle.

## Why it matters

- **Data you actually have.** Thumbs-up/down telemetry, QC-gated outputs, pass/fail trajectory labels — all directly usable. Pairwise collection stops being the bottleneck.
- **Agentic post-training unlock.** Long trajectories don't have natural pairs; KTO handles them.
- **Composes with downstream RL.** Use KTO on the cheap single-sign data; follow with [GRPO](grpo.md) or [RLVR](rlvr.md) on the smaller verifiable set.
- **Empirical parity with DPO** in the paired-data regime, and strictly better when paired data is unavailable.

## Gotchas & tricks

- **Reference level $z_0$ estimation is the fragile part.** A stale $z_0$ makes the policy learn in only one direction. Keep a short window and recompute each step.
- **$\lambda_D : \lambda_U$ tuning matters.** Start with the paper's default (undesirable weighted ~1–3× higher than desirable); tune on a held-out preference proxy.
- **Doesn't handle "both bad" cleanly.** If most of your undesirable data is only mildly bad, the gradient drives the policy harder than you want. Threshold or filter.
- **Not a drop-in for DPO when pairs are plentiful.** With dense pairs, DPO's variance is lower; use KTO when pairs are scarce or trajectory-level.
- **KL penalty is implicit.** The $\beta$ in $r_\theta$ plays the role of DPO's KL constant; too small and the policy drifts off-distribution.
- **Agentic use (Bathys-style): sign your trajectories cleanly.** Noisy signs (ambiguous "partial success") poison the gradient. Prefer a hard verifier on completion where possible.

## Sources

- Paper: *KTO: Model Alignment as Prospect Theoretic Optimization* — Ethayarajh et al., 2024. The source paper for the loss, the prospect-theory framing, and empirical parity-vs-DPO results.
- Paper: *Bathys: Advancing Deep Search Agents* — 2026 — arXiv:2611.32660 — uses KTO as the preference stage for deep-search trajectories, chained with CM-GSPO online RL.
