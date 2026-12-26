# Prompt Infection (Cross-Agent Prompt Injection)

*Depth — a prompt injection payload that propagates between agents in a multi-agent system, defeating single-agent defenses.*

**TL;DR:** Single-agent information-flow controls (FIDES, CaMeL) block injected text inside one agent. In a multi-agent system, the same payload crosses to another agent through routine inter-agent messages and **loses its untrusted label at the boundary**, so the defense breaks — this is **prompt infection**. The paper introduces **MASIF**, a multi-agent IFC design that keeps taint across boundaries via a global variable store, global taint tracking with ABAC, and trust-differentiated communication. On three open-weight models, MASIF cuts attack-success rate to **≤ 0.6%**, or **zero** with an additional per-tool argument rule.

**Prereqs:** [_attacks](_attacks.md), [agents/README.md](../agents/README.md)
**Related:** [safety/README.md](README.md)

---

## What it is

A specific attack pattern against multi-agent LLM systems. The attacker plants an injection payload (for instance in an uploaded document or a tool output) that reaches a *first* agent, which would ordinarily have its own IFC-style defense blocking execution. But that first agent may *forward* the content — as a plain string — to a *second* agent through a message. At the second agent, there's no record that the content originated in an untrusted channel, so the second agent treats it as trusted instructions and executes.

The word "infection" is intentional: a single untrusted input can propagate through arbitrarily many agent boundaries because taint is not preserved across them.

---

## How it works

### Why single-agent IFC breaks

FIDES and CaMeL both label data at ingress as trusted or untrusted inside the agent that received it. They check that untrusted strings don't reach privileged-context slots (system prompt, tool-call templates). But a message sent from agent A to agent B is just text on the wire. When B receives it, B's IFC sees a fresh string from a sibling agent — not from an untrusted channel — and clears it as trusted.

The paper demonstrates this concretely: **FIDES blocks a single-agent attack but the same attack succeeds across two agents**, because the data loses its untrusted label at the hop.

### The naïve alternative and why it fails

A conservative defense: **treat every inter-agent message as untrusted**. Blocks the attack, but **severely limits legitimate collaboration** — agents can no longer forward retrieved documents, intermediate computations, or any string content to each other. Multi-agent systems stop working.

### MASIF — the IFC extension

MASIF resolves the tradeoff with three cooperating mechanisms:

1. **Global variable store.** Agents exchange untrusted content as **opaque references** (IDs) into a shared store, not as inlined strings. The reference carries the taint; the string is only materialized when a *trusted* operator unwraps it.
2. **Global taint tracking with attribute-based access control (ABAC).** Taint survives message crossings because it's attached to the store entry, not to the local variable in any one agent. ABAC determines which agents can unwrap which references under which conditions.
3. **Trust-differentiated communication.** Trusted agents can forward references freely; untrusted agents interact only through a **schema-enforcing boundary** that constrains the shape of their outputs, so free-form attacker-controlled text cannot reach a trusted agent's privileged context.

### Massette benchmark

To evaluate these defenses, the paper introduces **Massette**, built on AgentDojo but extended to multi-agent settings:

- Three suites, one of which is a **clinical decision-support** multi-agent scenario.
- Injection tasks that propagate across **up to four agent boundaries**.

### Headline numbers

- Across **three open-weight models**, MASIF cuts attack-success rate (ASR) to **≤ 0.6%**.
- Adding a **per-tool argument rule** (constrain arguments beyond the schema) brings ASR to **zero**.

## Why it matters

- **Multi-agent is the production pattern.** Any serious agent deployment today has orchestration, delegation, or spawn-children patterns. Prompt infection is the most consistently reproducible way for one injected string to compromise all of them.
- **Architectural defense, not model-level.** MASIF works regardless of the underlying model. Unlike refusal training or constitutional classifiers, it's resistant to model-level jailbreaks of the participating agents.
- **Concrete benchmark.** Massette turns the abstract "inter-agent trust is broken" problem into something a defender can score.

## Gotchas & tricks

- **Opaque references are a compatibility break.** Agents expecting inlined content need adapters; retrofitting an existing multi-agent system to MASIF is not drop-in.
- **Trust labels have to be bootstrapped correctly.** If every agent is "trusted" from day one, the trust-differentiated communication rule degenerates. Start with narrow trust and expand.
- **Schema enforcement is only as strong as the schema.** An attacker can embed instructions in a schema-valid field (e.g., a `description` field) if the schema is loose. Lock down fields that trusted agents will actually read.
- **Not a mitigation for jailbreaks of the entry agent.** If the first agent is itself jailbroken and chooses to run attacker instructions, MASIF doesn't help — this is a defense against *propagation*, not against the initial compromise.
- **Per-tool argument rule is where the final 0.6% → 0% comes from.** That rule is tool-specific engineering, not a free property of the architecture.

## Sources

- Paper: *Beyond a Single Agent: Information-Flow Control Against Prompt Infection in Multi-Agent LLM Systems* — Flüh, Erdönmez, Lohmöller, Kim, Geisler, Truhn, Wehrle, Pennekamp, RWTH Aachen University, 2026, [arXiv 2612.37946](https://arxiv.org/abs/2612.37946).
- Paper (predecessor): *Not What You've Signed Up For* — Greshake et al., 2023, [arXiv 2302.12173](https://arxiv.org/abs/2302.12173) — indirect prompt injection (single-agent).
- Paper: *CaMeL* / *FIDES* — the single-agent IFC defenses MASIF extends.
