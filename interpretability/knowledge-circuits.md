# Knowledge circuits
*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** Treats factual knowledge inside a language model not as isolated feed-forward entries but as a **circuit** — a connected set of attention and MLP components that extract, route, and integrate the fact in context. CaKE+ is a continual knowledge-editing method built on this view: identify the circuit that uses a fact in multi-hop queries, then constrain edits to preserve that circuit while generating circuit-aware supervision. Fixes the "ripple-effect failure" where locate-and-edit methods (ROME, MEMIT) make a fact retrievable but not usable in reasoning.

**Prereqs:** [attention.md](../fundamentals/attention.md)
**Related:** [mla.md](../architectures/mla.md)

---

## What it is

Locate-and-edit methods (ROME, MEMIT) frame a fact as a single MLP key–value and overwrite that one entry. The fact can be recalled ("The capital of France is Paris") but downstream multi-hop queries ("What language is spoken in the capital of France?") often fail — the edited fact doesn't propagate.

Knowledge circuits reframe the fact: it is **distributed across a small subgraph** (attention heads that pick out the subject, MLPs that store the attribute, later attention heads that integrate it). An edit that only touches one MLP entry breaks the subgraph.

## How it works

CaKE+ has three parts:

1. **Circuit discovery.** For a fact $f$ and an evaluation query that uses $f$ in multi-hop reasoning, run attribution (activation patching / path patching) to identify the circuit $C_f$ — the set of heads and MLPs whose outputs are causally necessary for correct multi-hop use.
2. **Circuit-aware data generation.** Build training examples that exercise $C_f$ in context: not just direct recall of $f$, but multi-hop usages, paraphrases, and compositions. These form the supervision signal.
3. **Constrained parameter updates.** When editing, allow updates to parameters within $C_f$'s support but **penalize** changes to parameters that the circuit analysis marked as carrying unrelated facts. Keeps locality (nearby facts preserved) while improving multi-hop use.

## Why it matters

- **Reframes "editing worked" success criteria.** From "can we retrieve the fact?" to "does the model use the fact in reasoning?". The latter is the actual requirement for practical model updates.
- **Mech-interp meets practice.** Circuit analysis has mostly been a research tool; CaKE+ is one of the first demonstrations of using it to constrain a continual-learning procedure.
- **Improves over ROME/MEMIT on multi-hop benchmarks** without regressing locality or general capability (per the paper's experiments).
- **Suggests a general template.** Any model-surgery technique that only edits "where a fact lives" can be upgraded by also constraining "how the fact is used."

## Gotchas & tricks

- **Circuit discovery is expensive.** Activation / path patching needs careful baseline design and scales poorly with model size. Practical pipelines approximate with attribution scores and prune to top components.
- **Circuits are not always clean.** Some facts are represented redundantly across multiple partial circuits; constraining only one may miss the effective path.
- **Doesn't address value conflicts.** CaKE+ edits individual facts; it doesn't resolve what happens when two edits interact (fact A and fact B share circuit components with opposing updates).
- **Multi-hop benchmarks matter.** Reporting single-hop recall accuracy understates the problem. Use benchmarks like MQuAKE or similar multi-hop knowledge-editing suites to see whether an edit actually propagates.

## Sources

- Paper: *Knowledge Circuits for Knowledge Manipulation in Large Language Models* — Ningyu Zhang et al., Zhejiang University, 2026 — [arXiv:2612.09775](https://arxiv.org/abs/2612.09775).
- Background: path patching and activation patching (Anthropic circuits thread), ROME / MEMIT (Meng et al.).
