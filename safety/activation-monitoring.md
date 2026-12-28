# Activation Monitoring (Question-Conditioned)
*Depth — a single frozen-activation reader that scores many trained yes/no monitoring questions in one pass.*

**TL;DR:** Classical activation-probing trains one linear probe per property (one for scheming, one for sandbagging, one for knowledge denial, …) and reads activations N times to score N properties. *SafeJev* (Oxford/Stanford, 2026) trains a **single 9B reader** that compresses the frozen LLM's activations once and takes an arbitrary yes/no *monitoring question* as text input, then scores many such questions in one batched forward pass. On Llama-3.3-70B over 6 detection tasks: AUROC 0.768 vs 0.692 for a prompted-probe baseline, with batched-5-questions adding negligible latency.

**Prereqs:** [../interpretability/README.md](../interpretability/README.md)
**Related:** [cot-monitoring](cot-monitoring.md), [scheming](scheming.md), [sandbagging](sandbagging.md), [_scheming](_scheming.md)

---

## What it is

A **monitor** at deployment time wants to ask a growing list of yes/no questions about the base model's current hidden state:

- Is the model reasoning about deception right now?
- Is it denying knowledge it has?
- Is it about to sandbag this answer?
- Is it in a high-stakes agentic step?

Activation probing (train a linear classifier on hidden states) handles each question with its own trained probe and its own read pass over activations. This is O(N) in the number of probes per forward pass.

SafeJev replaces the N linear probes with a single **reader model** — a 9B-parameter model that takes:

1. A compressed representation of the base model's activations (one pass through a trained compressor).
2. The current yes/no monitoring question, as text.

and outputs a probability. Many questions can be batched over the same compressed activations.

## How it works

### The compressor

The base model's activations at a fixed layer (or a small set of layers) are fed through a trained compressor that reduces them to a single sequence of reader-model tokens. The compressor is trained jointly with the reader on a labeled corpus of (activation, question, label) triples. The compressor is small and fast — one base-model forward then one compressor pass.

### The reader

Prompt is the monitoring question in text; input tokens are the compressed-activation tokens prepended. Output is a yes/no logit. The reader is a 9B dense LLM, fine-tuned end-to-end on the labeled corpus.

### Batched monitoring

Because the compressed activations are the same per base-model forward, the reader can be run with a batch of $Q$ questions — one forward pass over the shared prefix, $Q$ logits out. Reported overhead for $Q = 5$: near-zero vs $Q = 1$.

### Training

Labels come from a mix of hand-curated detection tasks: knowledge denial, scheming-intent (from Apollo-style evals), sandbagging, jailbreak compliance, and a few benign-detection control tasks. The paper reports most of SafeJev's lead over prompted probes comes from **knowledge denial** — where the reader can condition on the question's specifics much more flexibly than a linear probe can.

## Why it matters

- **Scalable oversight needs scalable monitors.** Deployments grow their monitoring question list over time; keeping that list in a single trained reader rather than N probes avoids re-training and re-shipping per property.
- **Batched questions = near-free monitoring.** The marginal cost of adding one more yes/no question drops from "one more forward pass through the probe" to "one more row in the reader's batch."
- **Complements CoT monitoring.** CoT monitoring (see [cot-monitoring](cot-monitoring.md)) depends on the model externalizing reasoning in tokens. Activation monitoring reads the same model where it *computes*, catching non-externalized failure modes (sonnet-3.5-style sandbagging, instrumental alignment faking with no verbalization).
- **Direct interpretability use.** The reader's attention over compressed activations is a usable interpretability handle — easier to analyze than a pile of linear probes.

## Gotchas & tricks

- **Compressor training is the hard part.** A badly-designed compressor throws away the signal before the reader sees it. The paper trains the compressor jointly with the reader, not as a frozen autoencoder.
- **Base-model specificity.** The compressor and reader are trained for a specific base model (Llama-3.3-70B in the paper). Swapping the base requires re-training the compressor at least.
- **Risk of training the base to hide.** Same lesson as CoT monitoring: if activation monitoring is used as a *training* signal against the base, the base can learn to encode misaligned state outside the reader's sensitivity. Use as deployment-time read, not training reward.
- **Generalization to novel question types.** The reader works well on questions close to its training distribution. Novel categories (e.g., a new jailbreak family) may need fine-tuning; the reader isn't a general yes/no NLU model.
- **Not a lie detector.** Activation monitoring predicts the presence of a target *computation*, not the truthfulness of the output. Conflating the two is a common mistake with probes and applies here.

## Sources

- Paper: *SafeJev: Toward Scalable Monitoring through Question-Conditioned Activation Monitoring* — Wu, Wu, Lee, Yu, Liu, L. Clifton, D. Clifton, Oxford/Stanford, 2026 — [arXiv 2612.37326](https://arxiv.org/abs/2612.37326).
- Related: *Frontier Models are Capable of In-context Scheming* — Meinke et al., Apollo, 2024 — monitoring target distribution.
- Related: Linear-probe literature — Alain & Bengio 2016 and successors.
