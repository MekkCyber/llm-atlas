# Iterative Tree Search for Coding Agents (SWE-Xplorer)
*Depth — scale coding-agent compute by iterating search rounds rather than widening or deepening a single search.*

**TL;DR:** SWE-Xplorer scales coding agents by stacking repeated search *iterations* that reuse prior findings. Each iteration explores alternative repair paths, merges paths that reach the same code state, and keeps the strongest; a final tournament picks the submitted patch. On SWE-bench Verified with gpt-5-mini, iterations 3→5 lifts resolved rate 54.6→61.4% (vs SWE-Search's 54.2→54.8% over the same range), at lower reported cost than single-trajectory agents like Claude Code and OpenHands.

**Prereqs:** [README.md](README.md), [../post-training/reasoning/mcts.md](../post-training/reasoning/mcts.md)
**Related:** [../evaluation/livecodebench.md](../evaluation/livecodebench.md) · [../evaluation/humaneval.md](../evaluation/humaneval.md)

---

## What it is

A test-time scaling framework for coding agents whose primary scaling knob is "number of search iterations," not "depth of a single tree" or "number of parallel samples." Each iteration is a full tree search for a repair patch; successive iterations are seeded with the state the previous one reached, and they merge paths that converge to the same code state. The final patch is chosen by a tournament across surviving candidates.

## How it works

1. **Round 1 search.** Run a tree search for a candidate patch — nodes are repair actions (edit, test, revert, etc.), evaluation uses test-pass signals or a reward model. Produce a set of surviving leaf patches.
2. **Code-state merge.** Group leaves that produce identical repository states (same file diffs after normalization) into one. The merge is on *state*, not on token prefix — two different reasoning paths that land on the same diff collapse. This keeps iteration cost sublinear in rounds.
3. **Round $k$ search.** Seed each surviving state with a new search round, exploring alternative branches from that state. Reuse the tree-search node evaluator and reward model.
4. **Tournament selection.** After $K$ iterations, run round-robin comparisons between surviving patches using a judge model or test-set signal. Submit the winner.

Scaling behavior: each iteration adds a nearly-fixed cost per surviving state because merges hold the count down. The paper reports that 3→5 iterations gives a 6.8-point SWE-bench lift on gpt-5-mini while a comparable wider search gives <1 point.

## Why it matters

- **Iterate > widen for coding agents.** Diminishing returns on wider or deeper single searches hit earlier than on iterated searches, because iterations can use different reasoning paths while merge collapses repeated end-states.
- **State merge is the critical move.** Without it, iterations grow explosively; with it, the surviving set stays small and most compute goes into exploring genuinely-new states.
- **Beats single-trajectory agents at comparable cost.** Reported to outperform Claude Code and OpenHands on SWE-bench Verified at lower per-task compute in the paper's measurements.
- **Model-agnostic.** Works with multiple backbones and across two benchmarks reported in the paper.

## Gotchas & tricks

- **State-merge canonicalization matters.** Two diffs that are "the same edit" must be recognized as such — whitespace, import ordering, and trailing newlines can defeat naive equality. Normalize before hashing.
- **Tournament judge is a reward surface.** A biased judge converges all rounds onto the judge's preferred style. Use test-pass as the hard signal when available and judge only to break ties.
- **Round-1 tree branching dominates early.** First round has nothing to merge against. Keep round 1 branching modest and let merges collect wins in later rounds.
- **Not MCTS.** SWE-Xplorer uses a tree search over actions but is not MCTS as classically formulated — no explicit value model, no UCB-style exploration bonus (per the paper's description).
- **Cost accounting.** The "lower reported cost" vs single-trajectory agents depends heavily on the tournament judge's model cost. Budget-track the whole pipeline, not just the base search.

## Sources

- Paper: *SWE-Xplorer: Scaling Coding Agents through Iterative Tree Search* — Dihan, Ali, Parvez, 2026 — arXiv [2612.44936](https://arxiv.org/abs/2612.44936).
