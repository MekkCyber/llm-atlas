# Hidden-Profile Trap in LLM Multi-Agent Systems
*Depth — why adding agents often makes LLM committees worse, and a back-channel protocol that fixes it.*

**TL;DR:** LLM multi-agent systems overweight facts **shared** by multiple agents and underweight facts held by **only one** agent. The result: adding agents can *reduce* accuracy because each new agent amplifies the common pool and echoes rather than contributes. The fix is a **back-channel** in which agents exchange short fingerprints of what they know and then relay only the facts others lack. Large accuracy gains across four backbones; works for orchestrator-worker, latent-state communication, and real web-document retrieval.

**Prereqs:** [agents README](README.md)
**Related:** [certmem](certmem.md)

---

## What it is

A diagnosis and a fix, both tied to a classical social-psychology phenomenon (the hidden profile) manifesting in LLM-coordinated teams. The diagnosis: current multi-agent protocols measure quality by message volume, not by coverage. Agents rediscover facts their peers already have ("echo") and let unique facts drop out as noise.

The fix is protocol-level: before passing content, agents exchange *fingerprints* of the facts they hold and then transmit only the delta — facts that the recipient's fingerprint shows they lack.

## How it works

Protocol per communication round:

1. **Fingerprinting.** Each agent computes a compact signature (hashed concept list, sparse vector, short natural-language index) of its private facts.
2. **Exchange.** Agents broadcast fingerprints.
3. **Delta computation.** Each agent diffs its own fingerprint against incoming ones to identify unique facts.
4. **Targeted relay.** Each agent sends *only* unique facts, suppressing redundant ones.
5. **Aggregation.** The orchestrator (or any designated consumer) combines facts weighted by novelty, not by repetition count.

The paper also shows the same protocol works when "facts" are latent hidden states — the fingerprint compares subspaces rather than text, same accounting.

## Why it matters

- **Challenges a popular assumption.** "More agents = better coverage" is backwards when communication is unregulated — adding agents *increases* the chance of echo.
- **Cheap retrofit.** The back-channel is independent of any specific orchestration framework, so existing committees-of-LLMs can adopt it.
- **Extends past text.** Works for latent / hidden-state communication, which matters as multi-agent systems move toward learned message spaces.
- **Real-document gains.** Not just synthetic benchmarks: holds on real web-document retrieval settings, which are the actual target of orchestrator-worker systems.

## Gotchas & tricks

- **Fingerprint design is the handle.** Over-coarse fingerprints hide unique facts; over-fine ones inflate traffic. Hashed concept lists seem to be a reasonable default.
- **Trust assumption.** Agents must not strategically under-report their fingerprint; the paper studies cooperative teams.
- **Doesn't fix bad facts.** The back-channel improves *coverage*; it doesn't adjudicate conflicts. Pair with a mechanism like [certmem](certmem.md) when facts can be stale or inconsistent.

## Sources

- Paper: *More Agents, More Echo: Why LLM Multi-Agent Systems Overlook What Only One Agent Knows* — Huang et al., 2026 — https://arxiv.org/abs/2612.24280
