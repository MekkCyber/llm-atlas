# Prefix-Aware Agent Co-location (Cast)
*Depth — scheduler-level placement of multi-agent LLM traffic to maximize prefix reuse and expert locality.*

**TL;DR:** In multi-agent systems the same named agents (planner, critic, retriever) are called over and over with growing shared prefixes — a strong signal for prefix caching, *if* related agents land on the same serving replica. Cast is a scheduler that groups agents by predicted prefix retention and MoE expert reuse, driven by a cost model built from per-agent profiles, and adapts placements as workload shifts. Reports up to 44% call-latency and 42% job-completion-time reduction over the Agentix baseline.

**Prereqs:** [README.md](README.md), [../architectures/_moe.md](../architectures/_moe.md)
**Related:** [../architectures/deepseek-moe.md](../architectures/deepseek-moe.md) · [../architectures/mla.md](../architectures/mla.md) · [../systems/ray.md](../systems/ray.md)

---

## What it is

A placement scheduler for multi-agent LLM serving. The input is a workload of agent calls (planner, critic, retriever, tool executors, etc.) sharing prefixes through system prompts, retrieved docs, and prior-turn context. The output is a per-replica assignment of agents, plus an online migration policy. The goal is to maximize two things at once: prefix cache hits (so prefill is cheap) and, for MoE backbones, expert locality (so fewer expert weights are read per step).

## How it works

Cast builds a **per-agent profile** that estimates:

- $p_{\text{retain}}(a, T)$ — probability that agent $a$'s prefix survives in a shared cache for time $T$ under current load.
- $C_{\text{miss}}(a)$ — missed-prefill cost (tokens × per-token prefill compute) if $a$ is displaced from cache.
- $C_{\text{step}}(a, g)$ — per-step cost when $a$ is grouped with agents in group $g$, reflecting MoE expert-set overlap (fewer unique experts activated → less weight traffic).

Given profiles, Cast picks groups using a cost model:

$$
\underset{g_1, \ldots, g_k}{\text{minimize}}\ \sum_{a} \big[ (1 - p_{\text{retain}}) \cdot C_{\text{miss}} + C_{\text{step}}(a, g(a)) \big]
$$

The scheduler re-solves periodically (or when the workload drifts past a threshold) and migrates agents across replicas. A "locality-aware" bias keeps agents likely to call each other or share retrieved context on the same replica, so inter-agent context flows through the cache instead of across replicas.

## Why it matters

- **Prefix caching is largely solved for chatbots, not for multi-agent.** Single-user chats keep their own prefix; agent systems have dozens of agents sharing partial prefixes, and whether that reuse becomes a cache hit depends entirely on placement. Cast is the placement side of the problem.
- **MoE locality is a real second axis.** For MoE backbones (DeepSeek-MoE, Mixtral-style), the set of activated experts depends on the input. Co-locating agents whose activations overlap reduces expert-weight traffic per step.
- **Workload-adaptive.** Per-agent profiles let the scheduler specialize to the actual mix instead of relying on a static heuristic ("keep planner on replica 0").
- **Lives above the serving engine.** Plugs on top of any KV-cache-aware serving stack (vLLM, SGLang, etc.) — Cast makes the placement decision, the engine handles the cache.

## Gotchas & tricks

- **Profile warmup.** Cold start needs some traffic before $p_{\text{retain}}$ and $C_{\text{step}}$ are meaningful. Bootstrap with a conservative uniform placement, then switch over once profiles stabilize.
- **Migration cost.** Moving an agent flushes its cache on the source replica and refills on the destination — the move itself has to pay for itself over the next few calls. The scheduler should include migration cost in the objective, not just the steady-state term.
- **Expert-locality estimate needs the MoE router.** For non-MoE backbones the second term collapses; for MoE, the profile needs access to the router's top-K choices for each agent's typical inputs.
- **Shared-tool outputs are a hidden signal.** Agents that call the same retriever often share a late-turn chunk. The locality bias picks this up only if the retriever's output is in the cacheable prefix, not injected after a tool call.
- **Not a load balancer.** Cast optimizes locality; a plain load balancer would spread agents to equalize utilization. The scheduler needs an explicit load-cap term or you'll overload the "popular" replica.

## Sources

- Paper: *Cast: Locality-Aware Co-location for Efficient Multi-Agent LLM Serving* — Lim, Cho, Lee, Kwon, 2026 — arXiv [2612.46239](https://arxiv.org/abs/2612.46239).
