# Hardware-Aware Test-Time Scaling
*Depth — per-device cost modeling for reasoning-model test-time compute on personal laptops.*

**TL;DR:** Test-time scaling recipes (parallel samples, longer reasoning, bigger models) are typically written for server hardware. On a personal laptop the cost shape is different: on Apple Silicon, 8 parallel samples cost 2.7–6.1× one sample, not 8×, because KV reuse and batch economics change. Probe-Predict-Plan fits a three-term per-step cost model and ports it to new Macs via a two-minute hardware probe; predicts decode speed on unseen machines with 7.5–18.8% mean error, and a pre-registered run met time budgets where server-oriented cost models overran by 44–49%.

**Prereqs:** [README.md](README.md)
**Related:** [../post-training/reasoning/long-cot-rl.md](../post-training/reasoning/long-cot-rl.md) · [../post-training/reasoning/long2short.md](../post-training/reasoning/long2short.md)

---

## What it is

A method for choosing test-time scaling plans — serial longer reasoning vs parallel samples vs bigger model — when the deployment target is a personal device. Server-oriented cost models treat "parallel samples cost N×" because server batching is bounded by throughput; on personal laptops, memory-bandwidth pressure, unified memory, and small-batch kernel economics mean the cost of 8 parallel samples is a fraction of 8× the single-sample cost.

## How it works

1. **Three-term cost model.** Per-step decode cost is modeled as $C = a \cdot L + b \cdot B + c \cdot N$, where $L$ is sequence length, $B$ is parallel-sample batch, $N$ is model size (or some device-specific proxy). The three coefficients are device-specific.
2. **Hardware probe.** A two-minute microbenchmark runs a small reasoning model under varied $(L, B, N)$ configurations on the target machine and fits the coefficients. No training-data access, no benchmark run.
3. **Plan selection.** Given a time budget and a target reasoning model, enumerate plans (serial-long, parallel-small, bigger-serial, mixtures) and pick the one whose cost model stays under the budget. For verifier-available settings, majority voting or best-of-N over parallel samples is scored for expected accuracy; for non-verifier settings, use known accuracy curves vs reasoning length.
4. **Ongoing calibration.** If execution overruns the predicted time, update coefficients online — the probe is a starting point, not a final answer.

## Why it matters

- **Different cost shape on personal devices.** The server-vs-laptop gap for parallel-sample cost is the single biggest difference, and it flips the optimal test-time scaling plan for many budgets.
- **Transfers cheaply.** Two minutes of probing is a trivial up-front cost compared with the downstream wins of picking the right plan.
- **Pre-registered test.** On an unseen 8 GB laptop, probe-informed plans met their time limits on average; server-oriented plans overran two of the limits by 44–49%. This is the kind of concrete deployment claim local-LLM tooling has been missing.
- **General pattern.** The probe-model-plan loop is portable to other hardware (consumer GPUs, mobile NPUs) — the cost model's form is the same, only coefficients change.

## Gotchas & tricks

- **Probe does not capture thermal throttling.** On laptops, sustained workloads throttle after a few minutes; the probe runs cold. For long jobs, build in an online-update loop that re-fits coefficients as the actual run progresses.
- **Unified-memory effects can be nonlinear near limits.** Once the batch size pushes total KV + weights past available memory, cost jumps discontinuously (swap, refusal). Plan selection should keep a safety margin, not optimize to the edge.
- **"Bigger model vs longer reasoning" is model-dependent.** The tradeoff depends on the reasoning model's own CoT-length-vs-accuracy curve. Combine the device cost model with per-model accuracy curves measured separately.
- **Majority voting is a weak lever without verifiers.** The paper is explicit that, absent cheap answer-checking, majority voting underperforms "bigger model" or "longer reasoning" at the same cost.
- **Probe is not a benchmark.** It fits cost, not accuracy. The accuracy side needs a separate calibration pass per model.

## Sources

- Paper: *Probe, Predict, Plan: Hardware-Aware Test-Time Scaling on Personal Devices* — Deshmukh, 2026 — arXiv [2612.40754](https://arxiv.org/abs/2612.40754).
