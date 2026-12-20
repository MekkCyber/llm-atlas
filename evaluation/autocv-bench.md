# AutoCV-Bench
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A benchmark that asks frontier models to *build deployable computer-vision systems* rather than act as end-to-end predictors. 46 application-level CV problems across six domains, each with a human-expert reference and a compute budget. Two settings: an Independent CV Agent that handles the full pipeline, and a CV Expert that plans while a fixed coding agent implements — isolating "design taste" from code generation.

**Prereqs:** [README.md](./README.md)
**Related:** [../multimodal/README.md](../multimodal/README.md)

---

## What it is

Frontier models are strong at semantic understanding but unreliable at precision vision tasks (keypoint, segmentation, dense prediction) and expensive at scale. Deploying them as direct predictors is often the wrong framing. AutoCV-Bench reframes the eval: can the model *build* a vision system — pick a model family, assemble data pipelines, train, evaluate — rather than *be* the predictor?

The 46 problems span classification, detection, segmentation, dense prediction, retrieval, and multi-model pipelines across six domains. Each problem includes a human-expert-authored reference pipeline and a fixed compute budget.

## How it works

Two settings:

1. **Independent CV Agent.** The model is given the problem description and dataset access; it is responsible end-to-end for pipeline design, implementation, training, and evaluation.
2. **CV Expert.** The frontier model plans the pipeline (architecture choice, data augmentations, loss, hyper-parameter plan) but a fixed coding agent implements it. This isolates design decisions from code-generation competence.

Agents may use their own vision capabilities to *inspect* the data: plot samples, look at predictions, check annotations. The benchmark rewards this introspective loop.

Results:
- Frontier models beat the coding-agent baseline across settings.
- The best model varies with setting: one leads as Independent Agent, a different one leads as CV Expert — different models have different "design taste" strengths.
- Delegating implementation lifts average score 68.9 → 69.5 and cuts token cost 59%.
- Hard regimes: hidden distribution shifts, noisy labels, trained multi-model pipelines.

## Why it matters

- **Reframes vision capability as system-building.** This is how practitioners actually use frontier models — and the benchmark measures it directly.
- **Planning/implementation decoupling is a transferable eval design.** The same trick (Expert + fixed executor) isolates design from codegen in domains where codegen is a confound (data engineering, ML pipelines, infra).
- **Pushes on the *right* kind of vision weakness.** Pixel-level accuracy is being surpassed by dedicated models; the frontier contribution is in system assembly and iteration.

## Gotchas & tricks

- **Fixed coding agent matters.** The "Expert" setting depends on the implementer's strength; a strong implementer makes planning easier, a weak one amplifies planning defects.
- **Budget-vs-quality is the real test.** Score at the budget, not asymptotic — many plans would work with infinite compute.
- **Self-inspection rewards.** Models that look at their own outputs iterate better; be careful not to reward "inspection tokens spent" alone.
- **Reference pipelines are a floor, not a ceiling.** Human expert references are strong baselines but not optimal; models beating the reference are genuinely contributing.

## Sources

- Paper: *AutoCV-Bench: Can Frontier Models Autonomously Solve Computer Vision Problems?* — Rasheed, Kurpath, et al. (MBZUAI Oryx, 2026) — [arXiv:2612.29408](https://arxiv.org/abs/2612.29408).
