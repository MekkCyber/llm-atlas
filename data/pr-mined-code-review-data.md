# PR-Mined Code-Review Data
*Depth — reconstruct the under-review version of merged pull requests and use the discussion + follow-up commits as a verifiable supervision signal, as in LegoReview.*

**TL;DR:** Every merged GitHub pull request implicitly contains ground truth: reviewer comments, author replies, and follow-up commits that either implement a comment or don't. By reconstructing the pre-review file state and treating each discussion-reply chain as a verifiable trajectory (commenter's point implemented → signal says "reviewer right"; author argued and no change landed → "author right"), you can mine PR histories at scale into a training corpus for code-review agents. LegoReview: 556k merged PRs → 168k review tasks → 60k verified trajectories; fine-tuning a 35B model on these improves review quality *and* lifts general coding benchmarks.

**Prereqs:** [_data-curation.md](./_data-curation.md), [../post-training/rlvr.md](../post-training/rlvr.md)
**Related:** [quality-filtering.md](./quality-filtering.md) · [decontamination.md](./decontamination.md)

---

## What it is

A curation pipeline that turns Git history into verifiable code-review data. Inputs are public GitHub PRs with merged histories; outputs are structured training examples:

- `pre_review_state` — the files as they looked at the first push.
- `review_discussion` — the thread of reviewer comments and author replies.
- `verdict` — for each comment, "implemented" or "rebutted," derived from whether a matching change appears in a later commit of the same PR.
- `final_state` — the merged version.

The verdict is the verification signal: a reviewer whose comment was followed by a matching patch is "right"; a reviewer whose comment the author pushed back on and nothing changed is "wrong" for that comment.

## How it works

1. **Reconstruct.** Walk PR commit history. The state at the first review-requested commit is the under-review state. Parse the review API for inline comments and their anchors.
2. **Pair comments to follow-ups.** A later commit's diff is compared to each inline comment's location and intent (via LLM heuristic). A match strong enough to count is tagged "implemented"; the rest are "rebutted" (with ambiguity cases dropped).
3. **Verify.** Run a cheap verifier that checks the final-state code satisfies the "implemented" comments (as the merged state provides ground truth). Discard trajectories where the verifier disagrees with the inferred verdicts.
4. **Filter.** Deduplicate near-identical PRs, filter PRs with bot-generated reviews, filter very long threads whose signal-to-noise is poor.
5. **Package.** Each surviving trajectory becomes an SFT sample for the review model: `(pre_review_state, comment → verdict + reasoning)`.

LegoReview reports 556k → 168k review tasks → 60k verified trajectories; the shrinkage reflects the verifier's strictness.

## Why it matters

- **Scaling frontier for code-review agents.** Hand-labeled review data is small and slow; PR histories are large and self-labeled.
- **Transfers beyond review.** The paper reports that joint training with review data also lifts general coding scores, suggesting review trajectories carry useful code-reasoning supervision.
- **Template for other "discussion → fix" workflows.** Issue triage, bug-fix PRs, security reviews, doc reviews — anywhere the fix-or-not decision is recorded in a merged commit — the same mining pattern applies.

## Gotchas & tricks

- **Author-reviewer dynamics are messy.** Not every ignored comment is "wrong" — reviewers get overruled for non-technical reasons. The verifier catches some; a per-comment confidence score helps downstream filtering.
- **License and PII hazards.** PR histories include real names and email addresses. Scrub before training.
- **Decontamination from eval sets.** Many code-review and code-generation benchmarks sample from the same repos. Dedup by repo + semantic similarity, not just by SHA.
- **Bot-generated review noise.** Dependabot, formatting bots, and CI-generated comments can swamp the corpus if not filtered.
- **Reconstruction isn't always clean.** Force-pushes, squash merges, and rebase workflows can hide the under-review state. Skip PRs where history can't be reconstructed with high confidence.
- **Reviewer quality varies.** A high-quality reviewer's "implemented" verdict is stronger signal than a low-quality one's. Weighting by reviewer reputation is a natural extension.

## Sources

- Paper: *LegoReview: Scaling Code Review Data with Verification from Pull Request Histories* — 2026, arXiv 2612.00862.
- Related: [_data-curation.md](./_data-curation.md) (general curation patterns), [../post-training/rlvr.md](../post-training/rlvr.md) (verifier-as-signal framing).
