# Context Engineering

*Taxonomy — training-free methods that steer an LLM at inference time by having it generate its own instructions or offline-trial experiences, then conditioning subsequent queries on them.*

**TL;DR:** "LLM-as-context-engineer" (LCE) methods — self-generated instruction books, experience summaries, reflection traces — are the training-free alternative to RL post-training. Under a unified benchmark (Xu et al. 2026), **no LCE method consistently beats plain chain-of-thought** across datasets and model families, and gains correlate *negatively* with trajectory-failure diversity. The class is real but narrow: it helps mostly with instruction adherence, not with raw reasoning capability. Treat it as prompting craft, not post-training.

**Related taxonomies:** [../post-training/_rl.md](../post-training/_rl.md) — the training-based alternative.
**Depth files covered here:** (none yet — the class's depth-worthy methods are mostly subsumed by CoT.)

---

## The problem

RL post-training is expensive and requires infrastructure. Prompt engineering is cheap but model-specific. Between them sit methods where **the LLM itself produces the steering signal**: it runs offline trials, writes an instruction book, summarizes failures, or generates a trajectory to retrieve from at test time. These are called context-engineering methods. The hope is RL-like gains without training.

## The shared pattern

Every LCE method has three steps:

1. **Trial.** Run the LLM on a training-task distribution to get successes and failures.
2. **Extract.** The LLM summarizes what distinguishes success from failure — as an instruction, a rule, an example, or a stored episode.
3. **Apply.** At test time, condition on the extracted artifact (prepend to the prompt or retrieve against the query).

Methods differ in: trial budget, extraction format (instructions vs examples vs rules), and storage / retrieval shape.

## Variants

| Technique | Extraction | Application | Notes |
| --- | --- | --- | --- |
| Zero-shot CoT | None | "Let's think step by step" | The hard-to-beat baseline. |
| Self-Refine | Critique + revise | Apply inline | Modest, inconsistent gains. |
| ReAct | Thought-action trace | Prepend | Agentic prompting pattern. |
| OPRO | Optimize the prompt itself | Replace | Prompt-space search. |
| Reflexion | Episode memory of failures | Retrieve on query | Works best on few-shot tasks. |
| ExpeL / APE / Promptbreeder | Generated rule/instruction books | Prepend | LCE umbrella. |
| TextGrad / DSPy signatures | Learned prompt graphs | Replace | Closer to compiler than LCE. |

## How to choose

- **Default:** zero-shot CoT. It's the floor every LCE method has to beat on a controlled benchmark; most don't.
- **Few-shot tasks with explicit success criteria:** Reflexion-style episode memory. The only category Xu et al. find consistent gains in.
- **Instruction adherence matters more than raw capability:** LCEs help here specifically. If your agent follows format but gets reasoning wrong, you have a prompting problem, not a capability problem.
- **Budget to run many trials:** OPRO or prompt-space search. Diminishing returns past a few hundred trials.
- **Have the infrastructure for RL:** skip LCE entirely. RL post-training on the same tasks beats LCE methods materially.

## Adjacent but distinct

- **In-context learning.** Static few-shot examples hand-authored at inference time. The non-LCE baseline.
- **RAG.** Retrieves external knowledge, not self-generated steering. Complementary, not competing.
- **Post-training (SFT, RL).** Modifies weights, not context. The expensive-but-reliable alternative.

## Sources

- Paper: *Revisiting LLMs as Context Engineers* — Xu et al., NUS / USTC / U. Chicago, 2026 — [arXiv:2611.30494](https://arxiv.org/abs/2611.30494). The unified-benchmark re-eval that this taxonomy summarizes.
- Paper: *Reflexion* — Shinn et al., 2023 — the strongest LCE variant per Xu et al.
- Paper: *OPRO* — Yang et al., 2024.
- Paper: *ExpeL* — Zhao et al., 2023.
