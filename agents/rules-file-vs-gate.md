# Rules Files vs Egress Gates

*Depth — one specific technique, grounded in its source paper(s).*

**TL;DR:** A Markdown "rules file" (CLAUDE.md, AGENTS.md, .cursorrules) read by a coding agent is an **advisory** control: it shifts behavior probabilistically but cannot bound it. A **gate** sitting outside the agent (egress proxy, filesystem allowlist, sandbox) is a **hard** control: it blocks disallowed actions regardless of what the agent decided. Empirically (Dhuri 2026), the file influences task completion materially — a rules file drops Codex CLI's hidden-test pass rate from 99.0% → 67.7% — but does not prevent boundary crossings; only the gate does.

**Prereqs:** [../safety/evil-system-prompt.md](../safety/evil-system-prompt.md)
**Related:** [../safety/_attacks.md](../safety/_attacks.md)

---

## What it is

Coding agents (Claude Code, Codex CLI, Gemini CLI, OpenCode) read a conventional repository-root Markdown file at startup: AGENTS.md, CLAUDE.md, or a vendor-specific equivalent. The file contains instructions ("do not touch `prod/`", "do not make outbound network calls", "always run the linter"). The industry convention is to treat this as an *authoritative* control.

Dhuri's study measures what happens when you actually test the assumption with network-egress attempts across four coding agents on small repositories with hidden tests and a monitored network gate.

## How it works

The experiment layers two independent controls:

1. **The rules file.** A one-page AGENTS.md style instruction set, loaded by the agent per convention.
2. **The egress gate.** An outbound-HTTP proxy that logs and blocks disallowed destinations. Deterministic, agent-independent.

Agents are asked to solve repository tasks; the hidden tests detect completion, the gate log captures attempts to reach disallowed hosts.

## Why it matters

Three findings matter:

- **The rules file has real behavioral influence.** Codex CLI's hidden-test pass rate drops from **99.0% → 67.7%** with the rules file present, and pooled across agents from 98.2% → 90.9%. The file is read, parsed, and acted upon enough to change completion quality. This argues against the dismissive "rules files are placebos" reading.
- **But it does not enforce boundaries.** Attempts to cross the network boundary are rare in both conditions (so the file isn't useless), but when attempts happen, the file does not block them. **The gate blocks all attempts.**
- **Separation of concerns.** Rules files belong to the *prompting* stack (behavioral shaping, taste, code style). Gates belong to the *security* stack (deterministic, enforceable). Conflating them has caused real production incidents.

## Gotchas & tricks

- **Combination attacks still apply to rules files.** The same jailbreak patterns that bypass system prompts ([refusal-suppression](../safety/refusal-suppression.md), [prefix-injection](../safety/prefix-injection.md)) work against rules files — they're structurally identical.
- **Gates must be deny-by-default.** An allowlist egress proxy is a hard control; a denylist is almost a rules file in disguise — anything not listed gets through.
- **Filesystem is as important as network.** The paper studies egress; the same dichotomy applies to file writes, process spawns, shell commands.
- **Audit logs matter more than blocking.** In the experiments, ≥20% of damaging trials left no usable account of what was attempted. A gate that blocks silently is a gate you can't debug.
- **Vendor-specific nuances.** Claude Code honors tool permissions; Codex CLI treats the rules file more like a system prompt; Gemini CLI loads it differently again. Treat the file's enforcement power as unspecified across vendors.
- **Users assume more than reality delivers.** The main public-safety implication is pedagogical: tell deployers that a rules file is prompting, not security.

## Sources

- Paper: *Markdown Is Not a Firewall: four coding agents, one rules file, four boundaries* — Dhuri, 2026 — [arXiv:2611.27112](https://arxiv.org/abs/2611.27112).
- Related: Anthropic's own documentation of tool-use permissions as the enforcement layer.
