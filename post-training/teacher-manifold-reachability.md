# Teacher-Manifold Reachability

*Depth — a statistical-manifold framework for when on-policy distillation can actually reach a teacher, and what to do when it can't.*

**TL;DR:** On-policy distillation only transfers behavior that lies on the student's representable manifold. Same-architecture RL teachers are reachable by construction; larger same-family teachers often are not — the student literally cannot parameterize the teacher's output distribution. The paper shows that **geometric mixtures of pre-RL and RL teacher distributions** sit closer to the student's manifold than the RL teacher alone, and that **domain-routed multi-teacher distillation** fits each domain better than averaging into one unreachable mixture.

**Prereqs:** [_on-policy-distillation.md](_on-policy-distillation.md), [grpo.md](grpo.md)
**Related:** [ecos.md](ecos.md), [ophd.md](ophd.md), [rejection-sampling.md](rejection-sampling.md)

---

## What it is

Treat every model's output distribution as a point on the **statistical manifold** parameterized by weights. A student at parameters $\theta_S$ can only express distributions in the submanifold $\mathcal{M}_S = \{\pi_{\theta_S}(\cdot \mid \cdot) : \theta_S \in \Theta_S\}$. On-policy distillation minimizes $\mathrm{KL}(\pi_{\text{student}} \| \pi_{\text{teacher}})$ by moving $\theta_S$ — but if $\pi_{\text{teacher}} \notin \mathcal{M}_S$, the best the student can do is **project** the teacher onto $\mathcal{M}_S$, and the projection may be far from the teacher.

This is why practitioner reports cluster on the same failure: distilling a larger RL-trained teacher into a smaller same-family student plateaus well before the teacher's performance, even with unlimited rollouts.

## How it works

Three practical recipes derived from the framework:

### 1. Reachability diagnostic

For a candidate (teacher, student) pair, measure the manifold distance $d(\pi_T, \mathcal{M}_S)$ by running a long OPD and checking the residual KL at convergence. A large residual = out-of-manifold; a small residual = reachable. Cheaper proxies: parameter-count ratio, architecture match, same tokenizer.

### 2. Geometric-mixture teacher

Instead of using the RL-trained teacher $\pi_T^{\text{RL}}$ directly, build a geometric (log-linear) mixture with the teacher's **pre-RL** checkpoint $\pi_T^{\text{base}}$:

$$\log \pi_T^{\text{mix}}(\cdot) = (1-\lambda) \log \pi_T^{\text{base}}(\cdot) + \lambda \log \pi_T^{\text{RL}}(\cdot) - \log Z$$

The mixture is empirically closer to the student's manifold than $\pi_T^{\text{RL}}$ alone, so the OPD residual KL shrinks. $\lambda \in [0.3, 0.7]$ typical.

### 3. Domain-routed multi-teacher

For multi-domain training, use a separate teacher per domain and route rollouts to the teacher matching the prompt's domain. A single global-mix teacher is often outside $\mathcal{M}_S$ even when each per-domain teacher is inside it; routing avoids the averaging artifact.

## Why it matters

- **Explains the failure cluster.** Size gap + RL teacher = unreachable. Not a tuning problem, a geometric one.
- **Principled recipe, not a trick.** Geometric mixtures and domain routing come out of the framework, not empirical search.
- **Transferable to other distillation stacks.** Same math applies to offline SFT distillation; the only thing that changes is where the student samples from.
- **Useful for teacher selection.** Before committing to a distillation run, run the diagnostic — cheaper than discovering the gap after a full training pass.

## Gotchas & tricks

- **Reachability is a property of the (student, teacher) pair**, not either alone. A student can reach one teacher and not another of the same size.
- **$\lambda$ is a dial between capability and reachability.** High $\lambda$ gives a strong but potentially unreachable mixture; low $\lambda$ falls back toward the base. Sweep it.
- **Domain routing needs good labels.** A misrouted prompt trains the wrong teacher; validation routers (e.g., a classifier trained on held-out prompts) are worth the effort.
- **Framework is observational, not predictive.** It says *when* distillation will fail, not *why* a particular architecture is the right fit.
- **Doesn't dodge entropy collapse** — ECOS still needed if you're extrapolating targets.

## Sources

- Paper: *Not All Teachers Are Reachable: A Statistical Manifold View of On-Policy Distillation* — Jing, Yang, Zhang, Tang, Liu, Li (ZTE Corporation) — 2026 — [arXiv:2612.11322](https://arxiv.org/abs/2612.11322).
