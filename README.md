# AMPED-MI-PD: 

## Direction

Research Questions:
- **RQ1**: Is geometry coherent across backbones?
- **RQ2**: Is geometry robust under degradation?
- **RQ3**: Does frozen embedding geometry predict generalization capabilities of a backbone even before training?
- **RQ4**: Can we identify ad hoc data augmentations to enhance the geometry towards better performance? (if RQ1 holds)

---

## Current Setup

Setup:
- Backbones: w2v-base, w2v-large, XLSR
- Corpora: ASVspoof2019, ASVspoof5, SpoofCeleb (+ MLAAD, In-the-Wild -- for RQ1)
- Frozen geometry matrices computed from the pretrained backbone:
  - NN-divergence (asymmetric)
  - KMD (symmetric)
  - MMD (symmetric)

Task adaptation for RQ3:
- Linear probing (backbone frozen + FC layer). Trying small MLP too (2 FC, ReLU).
- 3 backbones × 3 training corpora = 9 checkpoints
  
---

## RQ1: Geometric Coherence

**Result (N=10 corpus pairs, 5 datasets):**

| Metric | Coherence | Details |
|--------|-----------|---------|
| **KMD** | ✅ Yes | ρ=0.77–0.89, p≤0.07 across all backbone pairs |
| **NN-div** | ⚠️ Partial | ρ=0.67 (w2v-base ↔ large, p=0.06); xlsr diverges |
| **MMD** | ❌ No | ρ≈0.0–0.6, p>0.11; backbone-dependent |

**Preliminary Conclusion:** KMD captures backbone-agnostic corpus relationships; divergence and MMD are architecture-biased. KMD is the candidate for RQ3.

---
## RQ2 

TODO

---

## RQ3 (In progress)

Eval Procedure:
- Each checkpoint is evaluated on all corpora.
- Geometry/generalization correlation is computed over directed corpus pairs:
  train corpus → test corpus. Details below.

Correlation Procedure:
- Frozen geometry distances are correlated with cross-corpus EER using Spearman rank correlation (ρ).
- ρ ranges from -1 to +1:
  - +1: strong positive association
  - 0: no monotonic association
  - -1: strong negative association
- Statistical significance is estimated with a permutation test (p-value range: 0–1).
  
```
In progress
```

**Open questions**:
1. Is there a metric among NN-div/KMD/MMD that better correlates with EER? (Try AUC?)
2. Are there significant differences among backbones?
3. If no correlation is found, increase the no. of datasets / find other metrics.
4. If no correlation is found again, pazienza.

---

## Files

```
1__train_models.py           → train w/ linear probe
2__analyze_space.py          → extract embeddings, compute geometry
3__eval_models.py            → cross-corpus EER evaluation
4__correlate_geometry_generalization.py  → Spearman rho + permutation test
src/data_utils.py            → stratified_subsample(), dataset loaders
src/analysis_utils.py        → KMD, MMD, NN-divergence
config/local.yaml            → paths, hyperparams
```
