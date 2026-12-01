# Activation monitoring (Iris Cyber Probe pattern)

*Depth — real-time safety classification by probing a deployed LLM's internal activations token-by-token.*

**TL;DR:** Instead of running a second model to watch the first, attach a **small recurrent probe** to the serving model that reads internal activations at every generated token and flags harm in real time. The probe piggybacks on the model's existing forward pass — no second LLM call per step. Reflection's **Iris Cyber Probe (ICP)** is the concrete instance: trained on >1M labeled chunks from automated red-teaming + vendor data, calibrated to 5% FPR, it catches **93.1%** of harmful test chunks (vs. 72.7% for an LLM text monitor) at **0.6% throughput loss** at 64 concurrent users in vLLM/SGLang with the probe on a dedicated extra GPU.

**Prereqs:** [../interpretability/README](../interpretability/README.md), [cot-monitoring](cot-monitoring.md)
**Related:** [iris-content-guard](iris-content-guard.md), [_attacks](_attacks.md)

---

## What it is

A **streaming activation probe**: a small recurrent classifier that reads hidden states (one or more layers) of the deployed model at every generated token and produces an online harm score. Unlike text-level monitors, it does not wait for completed responses, and unlike LLM-as-judge monitors, it does not run a separate forward pass of a chat-sized model per step.

The probe is trained to predict harm *labels* on **chunks of agentic traces** — segments of input + model output where a human or automated process has marked harmful content. Calibration is done against a benign-trace FPR target (5% is the ICP operating point).

## How it works

### Architecture

```
serving model ──► hidden states h_t (one or more layers)
                          │
                          ▼
                 recurrent probe  (RNN / GRU / tiny transformer)
                          │
                          ▼
                 p_harm (binary or category scores)
```

- Hidden states are pulled from the same forward pass the serving model is doing anyway. No extra forward of a judge LLM.
- The probe is recurrent so it accumulates evidence across tokens cheaply — needed because a single token's activation is rarely conclusive.
- Output can be per-category (cyber misuse, jailbreak, bioweapon, …) with the same recurrent core and multiple heads.

### Training

- Collect agentic traces (serving-time logs, automated red-team outputs, vendor-provided labeled data).
- Chunk them into windows; label each chunk as harmful / benign (per category).
- Supervised training on activation sequences → chunk labels.
- Calibrate decision thresholds against a held-out benign-trace set to hit a target FPR.

### Deployment

- Run the serving model as usual; hook into one or more layers' activations.
- Stream activations to the probe (can live on a **dedicated extra GPU** to avoid stealing compute from the serving model).
- The probe emits a per-token harm score; the policy layer blocks, rewrites, or alerts.

Reported integration numbers (ICP): **0.6% output throughput loss** at 64 concurrent users on vLLM and SGLang when the probe runs on a dedicated extra GPU.

## Why it matters

- **Serving-tier cost for online safety.** Running a chat model as a judge per token is prohibitive. A recurrent probe is small enough to run at serving latency.
- **Earlier detection than text monitoring.** Activations carry signal before tokens are emitted — the probe can flag a harmful trajectory a few tokens into generation rather than after the complete response.
- **Reported 93.1% recall at 5% FPR** on cyber misuse, vs. **72.7%** for an LLM text monitor of comparable cost — the gap is the headline.
- **Composable with CoT monitoring and content-side classifiers.** Activation monitor, CoT monitor, output classifier — different layers of defense, different failure modes.

## Gotchas & tricks

- **Probe is tied to a specific base model.** Activations are model-specific; a probe trained on model A does not transfer to model B. Expect to retrain per release.
- **Which layer(s) to read matters.** Early layers are too raw; late layers are task-specific but may miss early signal. Mid-depth hidden states are the usual sweet spot; the paper's precise layer choice is in the ICP experiments.
- **Dedicated GPU is a deployment detail, not a requirement.** The probe is small enough to time-slice on the serving GPU; throughput numbers will shift accordingly.
- **Benign calibration set drift is the main production hazard.** FPR at deployment drifts up if the user distribution moves. Keep a rolling benign reference and recalibrate thresholds.
- **Adversarial robustness is open.** An attacker who can probe the model and the probe can craft activation-targeted attacks. ICP is calibrated against *natural* and *red-teamed* traces, not activation-targeted attacks.
- **Don't confuse with SAEs.** [Sparse autoencoders](../interpretability/README.md) are offline interp tools; the Iris probe is a lightweight online classifier. Different goals; a SAE could serve as a feature extractor *for* a probe.

## Sources

- Paper: *Monitoring Activations for Real-Time Detection of Cyber Misuse* — Stein, Gollapudi, Renardy, Fram, Reflection AI, 2026 — arXiv:2611.37857. Introduces Iris Cyber Probe (ICP), its recurrent architecture, training set, FPR-calibrated metrics, and the vLLM / SGLang integration numbers.
