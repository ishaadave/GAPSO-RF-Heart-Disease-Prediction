# Two-track study protocol

## Track A - paper-style reproduction

This is the supplied implementation preserved in `source_snapshot/`, executed without algorithm changes by:

```powershell
cd source_snapshot
python run_replication.py
```

It reproduces the paper's stated protocol: min-max normalization, fixed paper feature subsets (Cleveland: Cp, Fbs, Restecg, Exang, Slope, Ca, Thal; Statlog: Age, Sex, Cp, Fbs, Thalach, Exang, Slope, Ca, Thal), a 1,000-tree RF, 10-fold CV, and five 70/30 holdout repetitions. Its result is explicitly called a *paper-style reproduction*, not an independent validation, because source seeds and fold allocations are not provided.

## Track B - one small novelty: GAPSO-RF-Sparse

Only the inner-mask fitness changes:

`fitness_sparse(mask) = mean(inner-CV ROC-AUC) - 0.01 * (selected_features / 13)`.

All other search controls remain matched to GAPSO-RF: binary masks, the same significant-feature initialization, crossover, discriminate mutation, rejected-individual PSO rehabilitation, RF configuration, seed, inner folds, outer splits, and maximum unique-mask budget. This is a complexity-aware wrapper objective: it asks whether equal predictive discrimination can be retained with fewer clinical attributes.

## Claims allowed by this protocol

1. Report predictive discrimination (outer ROC-AUC), feature count, and runtime separately.
2. Call the variant beneficial only if its mean outer ROC-AUC is at least the original's minus 0.01 and it reduces mean feature count; call it predictively better only if its mean outer ROC-AUC rises by at least 0.02 without using more features.
3. Do not use the outer test data in selection, preprocessing, or penalty calibration.
4. Do not claim exact numerical agreement with the paper unless the unseen seeds, split assignment, and missing optimizer details are supplied.

## Commands

```powershell
# Finished smoke evidence for Track B
python research_benchmark.py --mode smoke

# Higher-budget Track B evaluation (resumable per-split CSV writes)
python research_benchmark.py --mode full --out results_full
```
