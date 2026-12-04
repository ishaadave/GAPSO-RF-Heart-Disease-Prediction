# Critical paper-style replication report

## Scope

Fresh execution used `source_snapshot/run_replication.py`, then the same source RF and preprocessing were re-executed through `fresh_paper_logger.py` to retain per-split results. The fixed-subset condition means the paper's published subset was supplied directly; it is **not** a learned-GAPSO result.

## Paper reference extracted from Tables 14 and 16

Table 14 is Statlog and Table 16 is Cleveland. The paper reports ten-fold means and a mean over five 70/30 holdout runs, but does not disclose split seeds or fold membership. The documented fixed subsets (Table 15) are Cleveland: Cp, Fbs, Restecg, Exang, Slope, Ca, Thal (7/13); Statlog: Age, Sex, Cp, Fbs, Thalach, Exang, Slope, Ca, Thal (9/13).

## Published versus fresh result (percentage points)

| dataset   | validation    | feature_setting    |   paper_table |   paper_accuracy_percent |   paper_precision_percent |   paper_recall_percent |   paper_roc_auc_percent |   accuracy_percent |   precision_percent |   recall_percent |   roc_auc_percent |   accuracy_difference_pp |   precision_difference_pp |   recall_difference_pp |   roc_auc_difference_pp |
|:----------|:--------------|:-------------------|--------------:|-------------------------:|--------------------------:|-----------------------:|------------------------:|-------------------:|--------------------:|-----------------:|------------------:|-------------------------:|--------------------------:|-----------------------:|------------------------:|
| Cleveland | 10-fold CV    | all_features       |            16 |                    83.17 |                     83.72 |                  78.26 |                    91.3 |              83.14 |               82.73 |            87.94 |             90.13 |                    -0.03 |                     -0.99 |                   9.68 |                   -1.17 |
| Cleveland | 10-fold CV    | fixed_paper_subset |            16 |                    87.8  |                     89.76 |                  82.61 |                    92   |              86.39 |               86.92 |            89.74 |             90.45 |                    -1.41 |                     -2.84 |                   7.13 |                   -1.55 |
| Cleveland | 70/30 holdout | all_features       |            16 |                    89.01 |                     87.97 |                  84.78 |                    91   |              80.44 |               80.14 |            85.6  |             88.77 |                    -8.57 |                     -7.83 |                   0.82 |                   -2.23 |
| Cleveland | 70/30 holdout | fixed_paper_subset |            16 |                    95.6  |                     97.44 |                  92.68 |                    94   |              81.98 |               81.7  |            86.8  |             88.73 |                   -13.62 |                    -15.74 |                  -5.88 |                   -5.27 |
| Statlog   | 10-fold CV    | all_features       |            14 |                    81.85 |                     82.17 |                  86    |                    89.5 |              82.96 |               84.12 |            77.5  |             89.11 |                     1.11 |                      1.95 |                  -8.5  |                   -0.39 |
| Statlog   | 10-fold CV    | fixed_paper_subset |            14 |                    87.78 |                     87.26 |                  91.33 |                    91   |              82.22 |               83.59 |            75.83 |             88.89 |                    -5.56 |                     -3.67 |                 -15.5  |                   -2.11 |
| Statlog   | 70/30 holdout | all_features       |            14 |                    83.95 |                     86.36 |                  84.44 |                    91.9 |              85.68 |               86.87 |            80.56 |             92.06 |                     1.73 |                      0.51 |                  -3.88 |                    0.16 |
| Statlog   | 70/30 holdout | fixed_paper_subset |            14 |                    91.4  |                     89.58 |                  95.56 |                    92.6 |              84.2  |               85.45 |            77.78 |             91.89 |                    -7.2  |                     -4.13 |                 -17.78 |                   -0.71 |

## Feature-selection effect on accuracy

| dataset   | validation    |   paper_fs_effect_pp |   fresh_fs_effect_pp |
|:----------|:--------------|---------------------:|---------------------:|
| Cleveland | 10-fold CV    |                 4.63 |                 3.25 |
| Cleveland | 70/30 holdout |                 6.59 |                 1.54 |
| Statlog   | 10-fold CV    |                 5.93 |                -0.74 |
| Statlog   | 70/30 holdout |                 7.45 |                -1.48 |

## Fresh versus prior archived run

| dataset   | validation    | feature_setting    |   prior_accuracy_percent |   accuracy_percent |   fresh_minus_prior_pp |
|:----------|:--------------|:-------------------|-------------------------:|-------------------:|-----------------------:|
| Cleveland | 10-fold CV    | all_features       |                    83.14 |            83.1398 |                -0.0002 |
| Cleveland | 10-fold CV    | fixed_paper_subset |                    86.39 |            86.3871 |                -0.0029 |
| Cleveland | 70/30 holdout | all_features       |                    80.44 |            80.4396 |                -0.0004 |
| Cleveland | 70/30 holdout | fixed_paper_subset |                    81.98 |            81.978  |                -0.002  |
| Statlog   | 10-fold CV    | all_features       |                    82.96 |            82.963  |                 0.003  |
| Statlog   | 10-fold CV    | fixed_paper_subset |                    82.22 |            82.2222 |                 0.0022 |
| Statlog   | 70/30 holdout | all_features       |                    85.68 |            85.679  |                -0.001  |
| Statlog   | 70/30 holdout | fixed_paper_subset |                    84.2  |            84.1975 |                -0.0025 |

The fresh and prior accuracy values should match exactly because both use the same supplied code, datasets, versions, and deterministic seeds. The check verifies repeatability of the archive implementation, not agreement with undisclosed paper splits.

## What matched

* Both executions use 303 Cleveland and 270 Statlog observations, 13 features, the published fixed subsets, min-max scaling, a 1,000-tree Gini RF (depth 10; split=4; leaf=2), stratified 10-fold CV, and five stratified 70/30 holdouts.
* The source mapping sets Cleveland target 1 as disease present and maps Statlog 2 to 1 (and 1 to 0); precision, recall, and ROC-AUC are calculated for class 1.
* The source code's holdout procedure is five runs and averages metrics, which matches the paper's textual statement. Exact paper seeds remain unknown.

## What differed and evidence

* **Cleveland holdout differs substantially.** Fresh fixed-subset accuracy is lower than the published value. The source uses known seeds 42,49,56,63,70; the paper supplies no seeds, so split variation is directly supported as a plausible explanation but cannot be quantified against its unseen splits.
* **Statlog feature selection hurts in the fresh run** (see feature-selection effect table), whereas the paper reports gains. The label mapping is not an explanation within this rerun: it follows the supplied source consistently and class-1 precision/recall match that mapping. A different source dataset/provenance, undisclosed splits, implementation/version choices, or paper aggregation remain possible explanations.
* **Scaling precedes splitting in the source**. This lets validation/test feature ranges influence the min-max transform. It is a leakage mechanism, though trees are invariant to monotone per-feature transforms in most split behavior; it cannot credibly explain a paper mismatch by itself.
* **Fixed published subsets are optimistic if chosen using the entire dataset.** They answer whether those named features work on these splits, not whether GAPSO freshly discovers them without selection bias.

## Separate leakage-safe benchmark

The nested-CV benchmark is protocol-incompatible with Tables 14/16 and is not merged into this replication comparison. Its focused original-versus-penalty run found an overall ROC-AUC difference of +0.0056 and zero mean feature-count change; therefore the penalty variant is inconclusive, not superior.

## Verdicts

* Cleveland 10-fold: close but not exact; fixed subset helped fresh accuracy, but less than published.
* Cleveland holdout: not reproduced; the -13.62 pp fixed-subset accuracy gap is material.
* Statlog 10-fold: not reproduced; fixed subset reduced fresh accuracy.
* Statlog holdout: not reproduced; fixed subset reduced fresh accuracy.

## Viva-ready conclusion

The source archive is reproducible under its stated seeds, but the paper's reported results are not independently reproducible from the available details. The clean statement is not that the paper is wrong; it is that fixed datasets, subsets, and broad validation descriptions are insufficient to reproduce exact metrics without fold assignments, seeds, preprocessing timing, complete optimizer details, and dataset provenance. The saved evidence supports repeatability of the archive and documents non-reproduction of the paper figures.
