# Bidirectional KV transfer
*Depth — prefill reuses decode's KV cache across multi-turn agent rollouts.*

**TL;DR:** In disaggregated prefill/decode serving, the prefill of turn N+1 normally re-computes KV for the prefix it shares with turn N. Bidirectional KV transfer lets prefill *read* that KV back from decode and compute only the new tokens — about **99% of prompt tokens are reused** on multi-turn agent workloads. Extended to speculative decoding so only accepted-token KV is reused.

**Prereqs:** [attention](../fundamentals/attention.md)
**Related:** [stridekv](stridekv.md), [intellect-4 case study](../case-studies/intellect-4.md)

---

## What it is

A disaggregated-serving optimization for multi-turn agentic rollouts. The decode side holds the KV cache of the previous turn's accepted tokens; the prefill side pulls that cache back and only computes KV for the new user/tool tokens of the next turn.

## How it works

Standard disaggregated prefill/decode in vLLM-class stacks runs:

```
turn_N:
  prefill_node: KV_full = prefill(prompt_N)     # expensive: O(prompt_N)
  decode_node:  KV_full = recv(KV_full)
                emit tokens until stop
turn_N+1:
  prefill_node: KV_full_N+1 = prefill(prompt_N+1)   # recomputes shared prefix!
```

Bidirectional KV transfer flips the direction:

```
turn_N+1:
  prefill_node: KV_old = recv(KV_full_N) from decode_node
                KV_delta = prefill_new_tokens_only(prompt_N+1 - prompt_N)
                KV_full_N+1 = concat(KV_old, KV_delta)
  decode_node:  KV_full_N+1 = recv(KV_full_N+1)
                emit tokens
```

With speculative decoding, the paper reports only accepted-token KV is kept — rejected draft KV is discarded so it doesn't pollute the next turn's reuse.

## Why it matters

- **Multi-turn agents are prefill-heavy.** Each tool call adds a short chunk of new tokens on top of a growing prefix. Recomputing the whole prefix every turn wastes most of the prefill budget.
- **99% token reuse** on INTELLECT-4's agentic workloads — prefill cost collapses toward per-turn-delta cost.
- **Speculative-decoding-aware.** Reuse is still exact (not approximate) because only accepted KV is kept.

## Gotchas & tricks

- **Requires disaggregated serving.** A monolithic prefill+decode worker can also do prefix caching, but bidirectional transfer needs the two-node topology.
- **Transfer cost vs recompute.** For short prefixes the network transfer can be slower than recompute; a threshold check is needed per turn.
- **KV eviction policy.** Decode nodes must hold the previous turn's KV long enough for the next prefill to pull it; eviction policies have to account for likely next turns.
- **Position-encoding compatibility.** The transferred KV must stay valid under the position encoding; approaches that mutate K based on position (certain RoPE implementations) need extra care.

## Sources

- Paper: *INTELLECT-4* — Prime Intellect Team — 2026 — [arXiv:2612.35428](https://arxiv.org/abs/2612.35428)
