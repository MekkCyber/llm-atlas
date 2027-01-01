# CropChat — SWE benchmarks harvested from wild coding sessions

*Depth — a session-mining benchmark pipeline (SessionFarmer) and its 242-task open eval (CropChat).*

**TL;DR:** SessionFarmer turns real developer ↔ coding-agent sessions plus repo commit checkpoints into self-contained, executable software-engineering tasks: reproducible containers, synthesized task statements, quality rubrics, refined unit tests. The open release **CropChat** has 242 tasks across 61 public repos and 14 languages. Best reported configuration reaches 39.3% Pass@1; the same model shifts up to **8.4 points** between harnesses — the harness itself is a confound the field has been underreporting.

**Prereqs:** *(none — benchmark page)*
**Related:** [livecodebench.md](./livecodebench.md) · [humaneval.md](./humaneval.md) · [../agents/README.md](../agents/README.md)

---

## What it is

SWE-bench-style benchmarks hand-curate GitHub issues and pair them with a fix commit. That gives a clean, reproducible dataset but a narrow distribution — issues are usually isolated bug-fixes with test coverage already in place. Real developer use of coding agents is messier: ambiguous requests, partial context, multi-file changes, repo-specific conventions.

CropChat flips the direction: mine naturally-occurring *coding sessions* (developer prompts + agent replies + commits landed in the repo at that time) and rebuild each around a dockerized environment, a synthesized task statement, and a refined test harness. Goal-centered "work episodes" cluster a session's prompts into one coherent task.

## How it works

For each candidate session:
1. **Episode grouping.** Cluster prompts/commits into goal-centered work episodes.
2. **Container build.** Reconstruct a reproducible environment at the relevant commit (dependencies, build steps, fixtures).
3. **Task synthesis.** Distil a clean task statement and rubric from the session prompts + agent replies.
4. **Test refinement.** Expand or synthesise unit tests; keep tasks only where tests are deterministic and pass on the reference commit.

Outputs: CropChat (open, 242 tasks, 61 repos, 14 languages) and CropEnterprise (internal mirror of the same pipeline).

## Why it matters

- A data flywheel for SWE eval that is no longer bottlenecked by hand-written issue curation.
- The **harness effect** finding — up to 8.4 points on the same model by swapping agent framework — is a sharp methodological result on its own, independent of the specific number on CropChat.
- Cross-language coverage (14 languages) is broader than most SWE evals, which skew to Python.

## Gotchas & tricks

- Session mining inherits the skew of whoever's sessions were mined — expect coverage gaps in domains where coding agents are rarely used.
- Test refinement is a judgment step; two runs of SessionFarmer on the same raw sessions can produce slightly different CropChat task sets.
- Pass@1 numbers are **harness-dependent**: always report (model, harness) pairs, not bare model scores.

## Sources

- Paper: *Harvesting SWE Benchmarks from Wild Vibe Coding Sessions* — Zeng, Lan, Xu et al., 2026 — [arXiv:2611.02440](https://arxiv.org/abs/2611.02440)
