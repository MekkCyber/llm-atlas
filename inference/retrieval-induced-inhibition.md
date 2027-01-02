# Retrieval-Induced Inhibition (RII)
*Depth — a training-free, label-free attention-time intervention that suppresses a transformer's tendency to answer with outdated facts after an in-context update.*

**TL;DR:** **RII** (USC, 2027) fixes "proactive interference" in LLMs — the tendency to keep returning an old value after a fact has been updated mid-context. Certain attention heads act as retrievers; while the model reads, RII records what these heads attend to, and later attention weights to those same contents are dampened. No fine-tuning, no extra tokens, no labels. On a stress-test with 24 updates per key, Qwen2.5-7B goes from **1.7% to 73.3%** accuracy.

**Prereqs:** [architectures/multi-head-attention.md](../architectures/multi-head-attention.md)
**Related:** [interpretability/README.md](../interpretability/README.md)

---

## What it is

A behavioral intervention on attention weights at inference time. The cognitive-science inspiration is *retrieval-induced forgetting*: pulling an item from memory weakens later recall of related items that weren't retrieved. RII ports this to transformer attention: when a retrieval-oriented head pulls fact F_old from context, that same head's future attention to F_old's content is suppressed.

## How it works

1. **Identify retrieval heads.** Offline, using probes, flag attention heads whose attention mass concentrates on the token spans that the model ends up generating (signature of retrieval-style copying).
2. **During reading, log attended contents.** As the model reads the context, record, per retrieval head, the key-value positions it attends to most strongly.
3. **Apply inhibition at generation.** During the answer, subtract an inhibition term from the retrieval heads' attention logits on those logged positions. The term decays with how recently they were logged.
4. **Self-check.** A label-free probe tests whether applying RII would also suppress *current* valid facts — models where it would are flagged as poor candidates for RII.

Result: later (and therefore up-to-date) versions of a fact win by default, because earlier versions are actively inhibited.

## Why it matters

Turns a well-known LLM failure — stale-fact answering under in-context updates — into a surgical, inference-time fix. Fits a growing family of attention-editing techniques (activation steering, model editing) that sidestep fine-tuning for context-dependent behavior, and costs essentially nothing at inference.

## Gotchas & tricks

- The cost is false suppression of valid facts that *resemble* the updated ones. The self-check probe helps predict where this will be severe.
- Retrieval-head identification is model-specific; porting to a new family needs a fresh probing pass.
- Helps on 10/14 models tested, not all — models with weaker retrieval-head specialization see little gain.
- Combines naturally with RAG: RII suppresses outdated context; retrieval supplies the current context. The two don't fight.
- Not the same as in-context editing: RII leaves weights and context intact; it only reweights attention at generation.

## Sources

- Remembering Can Cause Forgetting, and Should: Retrieval-Induced Inhibition Against Proactive Interference in LLMs — Fayyazi, Shokoufa, Azizi, Baghaei Potraghloo, Kamal, Pedram (USC), 2027 — [arXiv:2612.48018](https://arxiv.org/abs/2612.48018)
