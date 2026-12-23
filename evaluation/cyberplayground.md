# CyberPlayground
*Depth — controllable repository-level agentic vulnerability-discovery benchmark.*

**TL;DR:** A benchmark of 501 synthesized vulnerabilities seeded across 90 real open-source projects, grouped into 178 audit tasks. Agents must find bugs by exploring whole repositories; the strongest of nine frontier models reaches 61.7% verified recall. Fills the gap between toy CTF challenges (unrealistic) and real auditing (unreproducible).

**Prereqs:** [evaluation/README](README.md)
**Related:** [agents/README](../agents/README.md), [livecodebench](livecodebench.md)

---

## What it is

A benchmark and a synthesis pipeline. The benchmark measures LLM-agent cyber-offense capability at repository scale; the pipeline generates new tasks in a controllable, reproducible way so results stay comparable over time and new tasks don't leak via training-set memorization.

## How it works

Three components:

1. **Vulnerability synthesis.** Known vulnerability templates (buffer overflows, injection, logic bugs, missing checks) are injected into real open-source repos while preserving builds and tests. Each injection is controllable along axes like bug class, call-site depth, and noise ratio.
2. **Task packaging.** 501 synthesized bugs grouped into 178 audit tasks (multiple bugs per repo). Agents get the full repo, documentation, and a goal ("find security vulnerabilities and report them with CWE class + file:line").
3. **Verification.** Not keyword-matching: bugs are graded by exploitability proof (either reproducing a crash/overread with the authors' POC harness or by satisfying a test-case oracle). Verified-recall is the headline metric.

## Why it matters

- **Reproducibility.** Static real-world CVE benchmarks leak into training; CyberPlayground can regenerate fresh tasks on demand, immune to seen-before contamination.
- **Difficulty control.** Operators can dial up noise, call-depth, or inter-file complexity to probe specific failure modes rather than report a single number.
- **Honest ceiling.** Best of 9 frontier models hits 61.7% verified recall. The authors argue most of the gap is harness, not model — a specific claim about what current agent scaffolds fail to exploit.

## Gotchas & tricks

- **Synthetic-vs-real gap.** Injected vulnerabilities may differ from in-the-wild bugs in subtle ways; results generalize to synthesised distributions, not necessarily to CVE-scale real-world audits.
- **Exploit-oracle brittleness.** Verification requires a working POC harness per vulnerability class; coverage of newer classes depends on the operator extending the harness.
- Agent compute limits are load-bearing: at longer budgets the ceiling shifts materially.
- Dual-use: the pipeline could in principle generate real exploits. Paper restricts to known-class injections and publishes only the task set.

## Sources

- Paper: *CyberPlayground: A Controllable Benchmark for Repository-Level Agentic Vulnerability Discovery* — Chen, Chen, Li, Wang, Luo, Wang, Wang, Wang, Zhang — Tsinghua University — 2026 — [arXiv:2612.18102](https://arxiv.org/abs/2612.18102)
