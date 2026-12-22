# Exclusive-Knowledge Loss in Weight Averaging
*Depth — weight-averaged models lose branch-exclusive facts even when aggregate benchmarks look preserved.*

**TL;DR:** [Model souping](model-souping.md) averages fine-tuned branches and is defended by the fact that benchmark aggregates stay flat. But **facts unique to one branch are reliably dropped** in the merge — a failure mode invisible to aggregate metrics. Tian (Beihang, 2026) builds **MergeWorld**, a controlled setup with per-fact training provenance; reproduces the loss ("Silent Exclusive-Fact Loss") in synthetic and open-weight merges; and proposes an **Allocation Law**: distribute per-fact training exposure across branches before merging to substantially improve retention. Paper also introduces per-fact ΔNLL screening and scale-normalized residuals as audit tools for merged checkpoints.

**Prereqs:** [model-souping](model-souping.md)
**Related:** [mid-training](mid-training.md), [_lr-schedules](_lr-schedules.md), [../evaluation/README](../evaluation/README.md)

---

## What it is

Three separable claims:

1. **Empirical.** When you SFT two branches on partially-disjoint fact sets and merge, facts seen only by one branch are often forgotten in the merged model — even when both branches individually retained them.
2. **Metric critique.** Standard benchmarks are blind to this: they do not probe per-fact retention and so report the merge as neutral or slightly positive.
3. **Allocation Law.** If each fact's training exposure is distributed across both (or all) branches to be merged — rather than being concentrated in one — retention after merging is much better. The merged model retains facts proportional to how many branches saw them.

## How it works

### MergeWorld

A controlled setup where each training fact has exact provenance. Two SFT branches are trained on overlapping but not identical fact sets. A merge (uniform average, or soup variants) produces the final model. Evaluation is **per fact**, not per benchmark: measure the probability the model assigns to each fact in both branches and in the merged model.

### Silent Exclusive-Fact Loss

Observed pattern: a fact learned by branch A but not branch B has high probability under A, baseline probability under B, and (after averaging) **probability below both** in many cases. The averaging drags A's learned representation toward B's unlearned one; on the specific fact dimensions that were only moved by A, the midpoint undershoots.

Reproduces on open-weight merges (public SFT + domain-adapt pairs), not just synthetic ones.

### The Allocation Law

The practical mitigation. Before merging, ensure each fact to be preserved is **seen by at least $k$ of the $N$ branches** (ideally $k = N$), rather than concentrated in one. The specific exposure budget per fact can be lower than the single-branch exposure and still preserve the fact, because the averaging reinforces rather than dilutes when multiple branches agree.

This reframes merging: not a "free lunch" on top of any two runs, but a technique that requires **coordinated training exposure** across branches to preserve what matters.

### Auditing tools

- **Per-fact ΔNLL.** For each fact of interest, compute the NLL before and after merging; flag facts whose NLL grew beyond a threshold.
- **Scale-normalized residuals.** The weight vector's component along the "exclusive fact direction" after merging; measures how much the merge pulled back toward the pre-training manifold.

## Why it matters

- **Direct critique of a widely-used technique.** [Model souping](model-souping.md) is standard in large-scale releases (OLMo 2, Llama 3, Kimi k1.5). This paper names a specific cost (exclusive knowledge loss) and gives a concrete fix.
- **Aggregate accuracy is not evidence of knowledge preservation.** For any merge-heavy pipeline, per-fact or per-sample evaluation is now the right unit; the ΔNLL audit is the minimal version.
- **Changes how Stage-2 / domain adapters should be merged.** If one branch holds safety-relevant or factually-critical content, concentrating that content in one branch is risky; Allocation-Law-style exposure is the mitigation.

## Gotchas & tricks

- **Merged knowledge ≠ averaged knowledge.** The linear-mode-connectivity argument that justifies [model-souping](model-souping.md) is about *shared-basin loss*, not about per-fact posterior preservation. The two are often confused.
- **Greedy souping doesn't fix this.** Greedy souping protects aggregate accuracy, not per-fact retention; a branch with critical exclusive facts can be accepted into the soup and still have those facts silently lost.
- **Re-training to compensate reintroduces training cost.** If the Allocation Law requires re-running branches with coordinated exposure, the "free quality" argument for souping weakens; whether the merge is still net-cheaper than a single bigger run becomes a case-by-case question.
- **Audit facts the stakeholders care about.** The ΔNLL screen is only as useful as the fact catalog it runs over; curate the probe set deliberately (safety facts, license facts, domain facts).
- **Works across merge recipes.** The paper's mechanism is not specific to uniform averaging — any merge that moves weights toward a shared midpoint has this failure mode (TIES, DARE, etc. included).

## Sources

- Paper: *Weight Averaging Silently Drops Exclusive Knowledge: Retention and Allocation in Language Model Merging* — Jinyu Tian, Beihang University, 2026 — [arXiv:2612.30467](https://arxiv.org/abs/2612.30467). MergeWorld setup, Silent Exclusive-Fact Loss, Allocation Law, and ΔNLL / residual audits.
- Related: [model-souping](model-souping.md) — the technique this paper audits.
