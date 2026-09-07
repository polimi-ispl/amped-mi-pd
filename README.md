# AMPED-MI-PD

## Overview

A project to investigate whether the **geometry of audio SSL embeddings** can predict and explain cross-corpus generalization in speech deepfake detection; and whether the same geometric reasoning can be extended to individual samples:

- **RQ1**: Can embedding topology predict cross-corpus generalization?
- **RQ2**: Can the same argument be extended to individual samples (OOD detection / opt-out)?

---

## Experimental Setup

**Backbones** (frozen, linear probing): `w2v-base`, `w2v-large`, `XLSR`, `wavlm-base`, `wavlm-large`, `hubert-base`

**Datasets**: ASVspoof 2019, ASVspoof 5, SpoofCeleb, DiffSSD, FakeOrReal, In The Wild, MLAAD

Each backbone is trained on each dataset with a single FC head (30 checkpoints total). Performance is measured via **Equal Error Rate (DD EER)** across all source→target pairs (30 cross-domain pairs per backbone).

---

## RQ1 — Corpus-Level Geometric Diagnostic

### Approach: Fisher LDA Transfer Score

A Fisher LDA direction `w` is learned from source domain embeddings (the hyperplane separating real from fake). Target domain embeddings are projected onto `w` and another EER is computed from here, the **SS EER**.

**Key result**: SS EER correlates strongly with DD EER (Spearman ρ towards 1), making it a **low-cost proxy for generalization** without needing to train on the target.

### Diagnostic Regimes

Two quantities characterize each source→target pair:
- **Direction alignment**: cosine similarity between source and target Fisher axes
- **Transfer gap**: `SS_EER(A,A) − SS_EER(A,B)`

These define 4 interpretable failure regimes:

| Regime | Direction alignment | Transfer gap |
|---|---|--------------|
| **Axis Mismatch** | Low | Low          |
| **Clean Transfer** | High | High         |
| **Coincidental Transfer** | Low | High         |
| **Intrinsic Overlap** | High | Low          |

This allows geometric reasoning about *why* a model fails on a target domain.

---

## RQ2 — Sample-Level Opt-Out Strategy

### Approach: Mahalanobis Distance

For each target sample `x`, compute Mahalanobis distances to the real and fake centroids of the source domain:
- `min_dist = min(dM(x, real), dM(x, fake))` : proximity to either class
- `diff = |dM(x, real) − dM(x, fake)|` : decisiveness

### 4 Sample Regimes

| Regime | min_dist | diff |
|---|---|---|
| **Near Decisive** | Low | High |
| **Near Ambiguous** | Low | Low |
| **Far Ambiguous** | High | Low |
| **Far Decisive** | High | High |

### Opt-Out Criterion

Keeping only **Near Decisive** samples (thresholds: `min_dist < 95th percentile`, `diff > 10th percentile` on source validation sets) yields a **14.75% relative EER improvement** on retained samples.

The `diff` metric alone achieves ~5.6% relative AURC improvement over random rejection.

---

## Summary

| Level | Tool                            | Result                                                                                 |
|---|---------------------------------|----------------------------------------------------------------------------------------|
| Corpus | LDA statistical (SS) EER        | Strong correlation with data-driven (DD) EER; diagnostic regimes explain failure modes |
| Sample | Mahalanobis `diff` + `min_dist` | Effective OOD opt-out; 14.75% EER improvement on Near Decisive samples                 |
