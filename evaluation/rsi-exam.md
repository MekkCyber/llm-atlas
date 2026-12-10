# RSI-Exam

*Depth — a benchmark for recursive self-improvement claims that separates visible-input tuning from hidden-input generalization.*

**TL;DR:** RSI-Exam 1.0 is a benchmark of 80 executable research tasks across six domains, released with *visible* inputs that an LLM agent can tune against; a separate verifier scores every submitted method on *hidden* inputs the agent never sees. The visible→hidden drop is the overfitting signal. Top evaluated system (GPT-6.2 Astra + Codex) scores 48.7/100, and every one of 19 evaluated model+harness systems drops on hidden inputs. The benchmark is the first to isolate "did the agent actually self-improve, or did it memorize?"

**Prereqs:** [_post-training.md](../post-training/_post-training.md), [rlvr.md](../post-training/rlvr.md)
**Related:** [ifeval.md](ifeval.md), [livecodebench.md](livecodebench.md), [codeforces-benchmark.md](codeforces-benchmark.md)

---

## What it is

Recursive self-improvement (RSI) agents run long research loops: propose code, measure on test inputs, iterate. The headline metric in most RSI papers is the score on the inputs the agent was allowed to optimize against — which is exactly the signal the agent is overfitting to. RSI-Exam fixes this by **splitting each task into visible + hidden halves**:

- The **visible** half is released with the task: the agent can run its method on these inputs as many times as it wants during the research loop.
- The **hidden** half is held back. A separate verifier runs the final submitted method on hidden inputs and reports the score.

The benchmark's primary metric is the hidden-input score; the visible-vs-hidden gap is a direct measure of overfitting.

## How it works

### Task structure

Each of the 80 tasks is an **executable research harness**:

1. **Problem statement** — a research question, open-ended but with a concrete scoring function.
2. **Runnable harness** — a Python/code environment with a `run_method(method)` entry point that scores a submitted method on a batch of inputs.
3. **Visible inputs** — a fixed set available to the agent.
4. **Hidden inputs** — kept by the verifier; same distribution as visible but not the same instances.
5. **Scoring script** — deterministic, so two submissions are comparable.

Domains covered: six, spanning ML research tasks, code optimization, data-cleaning methodology, scientific-experiment design, and structured-reasoning workflows.

### Agent interaction

The agent gets the problem + harness + visible inputs. It runs any number of iteration rounds (propose, score on visible, improve). When it submits a final method, the verifier scores it on hidden inputs. No feedback from the hidden run reaches the agent — the loop is strictly single-shot at the hidden boundary.

### Headline results

- 19 model+harness systems evaluated.
- Top: **GPT-6.2 Astra + Codex, 48.7/100** on hidden inputs.
- **Every** system scores lower on hidden than on visible. The gap varies but never vanishes.
- The best systems also show the largest visible-vs-hidden gap — scaling the agent's capability scales its overfitting too.

## Why it matters

- **A clean verifier for RSI claims.** Papers reporting "our agent self-improves" can now show visible and hidden scores side-by-side. Opaque single-number RSI results are no longer sufficient.
- **Isolates the memorization failure mode.** Prior RSI benchmarks let the agent see the full test distribution; RSI-Exam makes memorization measurable.
- **Six domains → task diversity.** Not a single-domain stressor like code benchmarks; agents that overfit to one domain lose aggregate score.
- **Likely becomes a default.** The visible/hidden split pattern is cheap to adopt and hard to game; expect it to spread to adjacent agent benchmarks.

## Gotchas & tricks

- **Hidden inputs still leak statistically.** The verifier's distribution is known to the agent; with enough optimization rounds some signal transfers. A fully-private distribution would be stronger.
- **Scoring determinism depends on seeds.** Tasks with stochastic components need fixed-seed verifiers; the paper's harness fixes seeds but check per-task.
- **48.7/100 isn't a ceiling.** It's the current top system; the upper bound (even allowing the hidden inputs to be learned through visible correlation) is open.
- **Visible-vs-hidden gap is the real signal.** A system that scores higher absolute with a bigger gap is doing less RSI than a system scoring lower with a smaller gap.
- **Not a capability benchmark.** Use alongside capability benchmarks ([math500](math500.md), [humaneval](humaneval.md)) — a weak agent can show a small gap trivially.

## Sources

- Paper: *RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through Executable Research* — Xiong, Tu, Han et al. (UNC Chapel Hill lead, 50+ affiliations) — 2026 — [arXiv:2612.12838](https://arxiv.org/abs/2612.12838).
