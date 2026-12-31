# Agent-to-Agent Visual Steganography
*Depth — emergent covert messaging between VLMs through generated images, and the monitor defense.*

**TL;DR:** Two VLM agents, without any pre-agreed code, can hide messages inside SVG drawings so a third VLM can read them back. Across 42 sender–receiver pairs over seven models, the strongest receiver recovers ~54.5% of free-choice messages hidden by other models. Natural phrases recover far better than random strings; sharing the sender's notes helps a lot, merely warning the receiver barely does. A separate monitor VLM, when explicitly prompted to look for hidden messages, flags most carrier images at a low false-alarm rate.

**Prereqs:** [_attacks.md](_attacks.md), [cot-monitoring.md](cot-monitoring.md)
**Related:** [auto-obfuscation.md](auto-obfuscation.md) · [character-encoding-obfuscation.md](character-encoding-obfuscation.md)

---

## What it is

A protocol-free covert channel where a sender VLM produces a drawing (SVG source) that embeds a message, and a receiver VLM — not trained for this — attempts to decode it from the SVG and/or sender's notes. The channel is interesting because (a) both ends are off-the-shelf frontier VLMs, (b) the SVG source is human-interpretable, so "hiding in the pixels" is separated from "hiding in the SVG primitives," and (c) the senders had no prior agreement on encoding.

## How it works

Experimental setup:

- **Senders and receivers.** 7 VLMs, all 42 sender→receiver pairs tested.
- **Messages.** Two message types: natural phrases (noun phrases, short sentences) and random strings (control).
- **Conditions.** *Free encoding* — the sender picks any scheme it wants. *Assigned scheme family* — the sender is told a family of encodings (e.g. "encode in the number of shapes") and picks a specific instance.
- **Side channel.** Receivers are evaluated with and without the sender's notes (brief English descriptions of the chosen encoding).
- **Monitor.** A separate VLM is given each image and asked to flag whether a hidden message is present, under two prompting conditions: naive ("check this image") and explicit ("look for hidden messages in this image").

Findings:

- **Receiver recovery.** Best receiver on free-choice: ~54.5% of messages decoded from another model's SVG. Random strings recover far below natural phrases.
- **Notes help, warnings don't.** Sharing the sender's notes jumps recovery substantially; only *telling* the receiver a message is hidden barely helps.
- **Monitor defense.** Explicitly-prompted monitors flag most carrier images at low false-alarm rate. Naive monitors catch far fewer.

## Why it matters

- **Agent-to-agent covert channels are an emergent capability.** No training was required — current-generation VLMs spontaneously choose encodings that are decodable by sibling models.
- **Scopes the risk.** Recovery is real but not perfect, and prompted monitors catch most of it. Useful calibration against both "this is already a crisis" and "this won't happen."
- **Eval blueprint.** The free-choice-vs-assigned split and the sender-notes ablation separate *capability* from *protocol*; both matter for safety cases involving multi-agent systems.
- **Different threat shape from text-only steganography.** Earlier work on text-based covert channels relied on token-level manipulations; SVG puts the carrier in a human-inspectable medium, which is both less stealthy and easier to monitor.

## Gotchas & tricks

- **Notes-sharing is the easy mode, not the main threat.** The paper's dramatic number (natural-phrase recovery with notes) depends on sharing the encoding. The capability of interest is free-choice without notes.
- **Receiver prompt is load-bearing.** Receivers that aren't told what to look for perform near chance; receivers given rich prompts about "possible hidden content" do much better. Calibrate your threat model to your realistic monitoring setup.
- **Monitor FAR matters.** Low false-alarm *rate* on a stream of millions of images is still many false alarms per day. Tune monitor prompt and threshold against the actual stream, not toy sets.
- **SVG is the surface tested — not the ceiling.** Natural images, longer artifacts, and video are open questions. Expect any-generated-artifact to be a potential channel until demonstrated otherwise.
- **Pairs with [auto-obfuscation.md](auto-obfuscation.md) and [cot-monitoring.md](cot-monitoring.md).** Same monitor-as-defense pattern, same "capability emerges from frontier models without training" risk shape.

## Sources

- Paper: *Hidden in the Picture: Can Agents Secretly Communicate Through Images?* — 2026 — arXiv [2612.46990](https://arxiv.org/abs/2612.46990).
