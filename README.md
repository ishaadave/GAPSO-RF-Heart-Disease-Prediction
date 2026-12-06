# GAPSO-RF: Heart Disease Prediction

## Research Paper Replication, Critical Analysis and Proposed Improvement

### 1. Reference Research Paper

**Title:** A hybrid GA and PSO optimized approach for heart-disease prediction based on random forest

**Authors:** Mohamed G. El-Shafiey, Ahmed Hagag, El-Sayed A. El-Dahshan and Manal A. Ismail

**Journal:** Multimedia Tools and Applications, 2022, Volume 81, Pages 18155–18179.

**DOI:** https://doi.org/10.1007/s11042-022-12425-x

### 2. Project Overview

This project reconstructs the GAPSO-RF methodology, which combines Genetic Algorithm (GA), Particle Swarm Optimization (PSO) and Random Forest (RF) for heart disease classification through optimized feature selection.

The project consists of three experimental components:

- Experiment A: Statistical analysis and replication using published feature subsets.
- Experiment B: Dynamic GA-PSO feature selection and Random Forest classification.
- Experiment C: Proposed GAPSO-Sparse improvement using a feature-count penalty.

### 3. Research Objectives

- Reproduce the statistical analysis presented in the original research paper.
- Implement hybrid GA and PSO-based feature selection.
- Apply the reported optimized Random Forest parameters.
- Compare reproduced results with published results.
- Investigate feature reduction, classification performance and computational efficiency.
- Identify methodological limitations and evaluate a proposed improvement.

### 4. Datasets

| Property | Cleveland | Statlog |
|---|---:|---:|
| Records | 303 | 270 |
| Input features | 13 | 13 |
| Target attributes | 1 | 1 |
| Class 0 | 138 | 150 |
| Class 1 | 165 | 120 |
| Missing values | 0 | 0 |
| Duplicate records | 1 | 0 |

Input features:

Age, Sex, Cp, Trestbps, Chol, Fbs, Restecg, Thalach, Exang, Oldpeak, Slope, Ca and Thal.

The supplied Cleveland binary encoding is preserved. Its clinical positive-class interpretation requires independent verification. Statlog labels are converted from 1 and 2 to 0 and 1.

### 5. Methodology

The reconstructed GAPSO-RF methodology consists of:

1. Dataset loading and verification.
2. Class-wise mean and standard deviation calculation.
3. Paper-defined T² statistical analysis.
4. Correlation analysis.
5. Significant-feature identification.
6. Min-Max normalization.
7. Binary chromosome initialization.
8. Modified tournament selection.
9. Crossover and discriminate mutation.
10. PSO-based reformation of rejected chromosomes.
11. RF-based fitness evaluation.
12. Optimal feature-subset selection.
13. Random Forest classification.
14. Performance evaluation.

Published significant features:

| Dataset | Significant features |
|---|---|
| Cleveland | Cp, Slope, Ca, Thal |
| Statlog | Cp, Oldpeak, Slope, Ca |

### 6. Dynamic GAPSO-RF Configuration

| Parameter | Value |
|---|---|
| Chromosome length | 13 |
| Population size | 50 |
| Generations | 30 |
| Tournament ratio | 0.26 |
| Crossover | Single-point |
| Crossover probability | 0.5 |
| Significant mutation probability | 0.001 |
| Cleveland ordinary mutation | 0.07 |
| Statlog ordinary mutation | 0.08 |
| PSO iterations | 3 |
| PSO inertia weight | 0.729 |
| PSO cognitive coefficient | 1.49445 |
| PSO social coefficient | 1.49445 |
| PSO velocity clipping | -4 to 4 |
| Fitness function | Inner-CV accuracy |
| Fitness RF trees | 100 |
| Inner CV folds | 3 |
| Final RF trees | 1000 |
| Random Forest maximum depth | 10 |
| Minimum samples split | 4 |
| Minimum samples leaf | 2 |
| Splitting criterion | Gini |
| Holdout ratio | 70:30 |
| Executed holdout seed | 42 |

The final classifier uses the reported Random Forest hyperparameters. Fitness-tree count, PSO parameters, ordinary mutation probabilities and other incompletely specified settings represent reconstruction assumptions or computational compromises.

### 7. Experiment A: Published Feature-Subset Replication

The statistical analysis and published feature subsets are reproduced separately from the dynamic feature-selection experiment.

| Dataset | Validation | Published accuracy | Reproduced accuracy |
|---|---|---:|---:|
| Cleveland | 10-fold CV | 87.80% | 86.39% |
| Cleveland | Holdout | 95.60% | 81.98% |
| Statlog | 10-fold CV | 87.78% | 82.22% |
| Statlog | Holdout | 91.40% | 84.20% |

This experiment uses the feature subsets reported in the original paper. It must not be interpreted as independently reproducing those subsets through dynamic optimization.

The original paper-style implementation also performs normalization before splitting, which limits its suitability as an independent leakage-controlled evaluation.

### 8. Experiment B: Dynamic GAPSO-RF Reconstruction

Both datasets successfully completed 30 generations of GA-PSO optimization.

#### Classification results

| Metric | Cleveland RF | Cleveland GAPSO-RF | Statlog RF | Statlog GAPSO-RF |
|---|---:|---:|---:|---:|
| Accuracy | 81.32% | 80.22% | 88.89% | 85.19% |
| Precision | 80.00% | 79.63% | 86.49% | 81.58% |
| Recall | 88.00% | 86.00% | 88.89% | 86.11% |
| Specificity | 73.17% | 73.17% | 88.89% | 84.44% |
| F1-score | 83.81% | 82.69% | 87.67% | 83.78% |
| ROC-AUC | 0.876585 | 0.866098 | 0.914198 | 0.930864 |
| Features | 13 | 8 | 13 | 8 |

#### Dynamically selected features

**Cleveland:** Sex, Cp, Trestbps, Fbs, Exang, Slope, Ca and Thal.

**Statlog:** Cp, Trestbps, Fbs, Restecg, Oldpeak, Slope, Ca and Thal.

Both datasets achieved a feature reduction of 38.46%.

#### Optimization performance

| Parameter | Cleveland | Statlog |
|---|---:|---:|
| Generations completed | 30 | 30 |
| Best inner-CV fitness | 0.886989 | 0.857143 |
| Unique feature masks | 1910 | 1967 |
| Cache hits | 3420 | 3363 |
| Optimization time | 1437.34 s | 1511.38 s |
| Baseline classification time | 3.0815 s | 2.0820 s |
| GAPSO-RF classification time | 2.9922 s | 2.9035 s |

Total execution time: 2961.72 seconds.

#### Comparison with the published paper

| Dataset | Published holdout accuracy | Dynamic reconstruction | Difference |
|---|---:|---:|---:|
| Cleveland | 95.60% | 80.22% | -15.38 percentage points |
| Statlog | 91.40% | 85.19% | -6.21 percentage points |

Only one dynamic holdout split per dataset was executed. The original paper's complete repeated holdout and 10-fold dynamic validation protocols remain incomplete.

Therefore, these differences are descriptive and are not directly equivalent repeated-validation comparisons.

### 9. Experiment C: Proposed GAPSO-Sparse

The proposed improvement adds a feature-count penalty to the optimization fitness function.

Fitness = Mean inner-CV ROC-AUC - 0.01 × (Selected features / Total features)

The objective is to investigate whether penalizing larger feature subsets can improve predictive performance while reducing feature-selection complexity.

This experiment uses a separate simplified GAPSO-inspired optimizer.

#### Experimental configuration

| Parameter | Value |
|---|---|
| Outer CV folds | 5 |
| Inner CV folds | 3 |
| Population | 10 |
| Generations | 5 |
| Maximum unique-mask budget | 40 |
| RF trees | 30 |
| Penalty coefficient | 0.01 |
| Random seed | 20261129 |

#### Results

| Dataset | Baseline AUC | Proposed AUC | Baseline accuracy | Proposed accuracy |
|---|---:|---:|---:|---:|
| Cleveland | 0.898822 | 0.909428 | 81.84% | 81.84% |
| Statlog | 0.896667 | 0.897222 | 82.22% | 82.96% |

| Metric | Baseline | Proposed |
|---|---:|---:|
| Cleveland mean features | 7.8 | 8.0 |
| Statlog mean features | 9.6 | 9.4 |
| Overall mean ROC-AUC | 0.897744 | 0.903325 |
| Overall mean features | 8.7 | 8.7 |

Mean ROC-AUC improvement: +0.005581.

The predefined success criterion required an AUC gain of at least 0.02 without an increase in mean feature count.

The proposed improvement did not satisfy this criterion. Consequently, its effectiveness remains inconclusive.

### 10. Critical Analysis

- The published T² equation uses weighted standard deviations rather than conventional pooled variances.
- The paper contains inconsistent descriptions of single-point and uniform crossover.
- Several GA and PSO hyperparameters are incompletely specified.
- Published significant-feature priors may incorporate dataset-level information.
- The reported RF hyperparameters were reproduced directly without independently repeating the original grid search.
- The dynamic experiment uses 100 trees for fitness evaluation and 1000 trees for final classification.
- Reduced feature count did not consistently improve accuracy or classification time.
- Statlog achieved improved ROC-AUC despite lower classification accuracy.
- Optimization introduced substantial computational overhead.
- The proposed benchmark uses evaluation-order-dependent RF seeds, limiting strict attribution of improvements to the feature penalty.
- The complete original dynamic validation protocol was not executed.

### 11. Project Structure

```text
GAPSO_RF/
├── data/
│   ├── cleveland_raw.csv
│   └── heart.dat
├── docs/
├── fresh_results/
├── results/
├── results_dynamic_fast_v2/
│   ├── cleveland_holdout_1/
│   ├── statlog_holdout_1/
│   ├── configuration.json
│   ├── all_split_metrics.csv
│   ├── summary.csv
│   └── paper_comparison.csv
├── results_new_full/
├── source_snapshot/
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── gapso_rf.py
│   ├── plot_results.py
│   ├── run_replication.py
│   ├── cleveland_raw.csv
│   ├── heart.dat
│   └── plots/
├── audit.py
├── build_critical_report.py
├── fresh_paper_logger.py
├── replicated.py
├── report.py
├── research_benchmark.py
├── verify_comparison.py
├── requirements.txt
├── README.md
└── .gitignore
```

The original reference paper is retained locally in the docs directory and excluded from GitHub pending redistribution-permission review.

Preliminary and interrupted experiments are retained separately in a local archive.

### 12. Installation and Execution

Install dependencies:

```bash
pip install -r requirements.txt
```

Run dataset audit:

```bash
python audit.py
```

Run the original paper-style replication:

```bash
cd source_snapshot
python -u run_replication.py
cd ..
```

Run the dynamic GAPSO-RF reconstruction:

```bash
python -u replicated.py --mode full --dataset both --protocol holdout --first-split --out results_dynamic_fast_v2
```

Run the proposed improvement benchmark:

```bash
python -u research_benchmark.py --mode full --scope comparison --out results_new_full
```

Run the complete supported dynamic validation protocol using a separate output directory:

```bash
python -u replicated.py --mode full --dataset both --protocol all --out results_dynamic_extended
```

The extended validation command is provided for future experimentation. Its complete execution has not been performed.

### 13. Generated Experimental Evidence

For each completed dynamic experiment, the project saves:

- Performance metrics.
- Baseline and GAPSO-RF predictions.
- Confusion matrices.
- ROC curves.
- Convergence graphs and CSV data.
- Selected feature masks.
- Training and testing indices.
- Configuration and recorded SHA-256 hashes.
- Combined performance summaries.
- Published-result comparisons.

### 14. Future Improvements

- Complete repeated holdout and 10-fold dynamic validation.
- Compare uniform and single-point crossover under identical settings.
- Perform significant-feature identification within training partitions.
- Independently reproduce the Random Forest grid search.
- Apply consistent RF fitness seeds across optimizer variants.
- Evaluate multiple optimizer seeds and statistical significance.
- Investigate early stopping and population diversity.
- Evaluate alternative feature-count penalties.
- Validate on larger independent clinical datasets.

### 15. Conclusion

This project successfully reconstructs the main **GAPSO-RF** architecture and evaluates its dynamic feature-selection behavior on Cleveland and Statlog datasets.

Both dynamic experiments completed 30 generations and reduced the input features from 13 to 8. The Statlog experiment achieved improved ROC-AUC compared with the all-feature Random Forest baseline, although classification accuracy decreased.

The separate GAPSO-Sparse experiment produced a modest mean ROC-AUC improvement but did not meet its predefined success criterion.

The published accuracy values were not fully reproduced. Differences in validation, crossover descriptions, optimization parameters and experimental configuration limit exact reproducibility.

The project is therefore presented as a paper-aligned reconstruction, critical reproducibility study and exploratory improvement experiment rather than an exact reproduction or clinically validated diagnostic system.
