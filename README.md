# AMPED-MI-PD: 

## Direction

Research Questions:
- **RQ1**: Does frozen embedding geometry predict generalization capabilities of a backbone even before training?
- **RQ2**: Do data selection strategies depend on the chosen backbone?
- **RQ3**: How fragile is this geometry under realistic degradations? 
- **RQ4**: Can we identify ad hoc data augmentations to enhance the geometry towards better performance? (if RQ1 holds)

---

## Current Status

**Dealing with RQ1:**

Setup:
- Backbones: w2v-base, w2v-large, XLSR
- Corpora: ASVspoof2019, ASVspoof5, SpoofCeleb
- Frozen geometry matrices computed from the pretrained backbone:
  - NN-divergence (asymmetric)
  - KMD (symmetric)
  - MMD (symmetric)

Task adaptation:
- Linear probing only (backbone frozen, shallow classifier trained)
- 3 backbones × 3 training corpora = 9 checkpoints

Evaluation:
- Each checkpoint is evaluated on all corpora.
- Geometry/generalization correlation is computed over directed corpus pairs:
  train corpus → test corpus. Details below.

Correlation analysis:
- Frozen geometry distances are correlated with cross-corpus EER using Spearman rank correlation (ρ).
- ρ ranges from -1 to +1:
  - +1: strong positive association
  - 0: no monotonic association
  - -1: strong negative association
- Statistical significance is estimated with a permutation test (p-value range: 0–1).
  
---

## RQ1 Early Result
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
