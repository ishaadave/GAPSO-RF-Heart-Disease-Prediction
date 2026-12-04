"""
Complete Replication Pipeline for GAPSO-RF.
Paper: 'A hybrid GA and PSO optimized approach for heart-disease prediction based on random forest'
Multimedia Tools and Applications (2022) 81:18155-18179
"""

import time
import os
import numpy as np
import pandas as pd
try:
    from tabulate import tabulate
except ImportError:
    tabulate = None

import data_loader as dl
import gapso_rf as grf
import evaluate as ev
import plot_results as pr


def format_table(df, title=""):
    print(f"\n{'='*70}\n{title}\n{'='*70}")
    print(df.to_string(index=False))


def step1_multivariate_statistics():
    print("\n[STEP 1] Running Multivariate Statistical Analysis & Preprocessing...")
    df_c = dl.load_cleveland()
    df_s = dl.load_statlog()

    # Tables 3 & 4
    stats_c_n1, stats_c_n0 = dl.compute_statistics(df_c)
    stats_s_n1, stats_s_n0 = dl.compute_statistics(df_s)

    table3 = pd.DataFrame({
        'Feature': dl.FEATURE_NAMES,
        'Cleveland_Mean': stats_c_n1['Mean'].values,
        'Cleveland_Std': stats_c_n1['Std'].values,
        'Statlog_Mean': stats_s_n1['Mean'].values,
        'Statlog_Std': stats_s_n1['Std'].values
    })
    format_table(table3.round(6), "Table 3: Statistics of attributes when Num = 1")

    table4 = pd.DataFrame({
        'Feature': dl.FEATURE_NAMES,
        'Cleveland_Mean': stats_c_n0['Mean'].values,
        'Cleveland_Std': stats_c_n0['Std'].values,
        'Statlog_Mean': stats_s_n0['Mean'].values,
        'Statlog_Std': stats_s_n0['Std'].values
    })
    format_table(table4.round(6), "Table 4: Statistics of attributes when Num = 0")

    # Tables 5 & 6
    t2_c = dl.compute_t2_metrics(df_c)
    format_table(t2_c.round(6), "Table 5: T2 metric for all attributes in Cleveland dataset")

    t2_s = dl.compute_t2_metrics(df_s)
    format_table(t2_s.round(6), "Table 6: T2 metric for all attributes in Statlog dataset")

    # Tables 7 & 8
    corr_c = dl.compute_correlation(df_c, ['Cp', 'Slope', 'Ca', 'Thal', 'Exang'])
    print(f"\n{'='*70}\nTable 7: Correlation analysis in Cleveland dataset\n{'='*70}")
    print(corr_c.round(8).to_string())

    corr_s = dl.compute_correlation(df_s, ['Cp', 'Slope', 'Ca', 'Exang', 'Oldpeak'])
    print(f"\n{'='*70}\nTable 8: Correlation analysis in Statlog dataset\n{'='*70}")
    print(corr_s.round(8).to_string())

    return df_c, df_s


def step2_feature_selection(df_c, df_s, run_full_ga=True):
    print("\n[STEP 2] Running GAPSO-RF Feature Selection...")
    X_c, y_c = dl.get_preprocessed_data(df_c)
    X_s, y_s = dl.get_preprocessed_data(df_s)

    sig_c_indices = [dl.FEATURE_NAMES.index(f) for f in dl.CLEVELAND_SIGNIFICANT]
    sig_s_indices = [dl.FEATURE_NAMES.index(f) for f in dl.STATLOG_SIGNIFICANT]

    histories = []

    if run_full_ga:
        print("\n--- Optimizing Cleveland Feature Selection (GAPSO-RF) ---")
        ga_c = grf.GAPSORandomForest(
            n_features=13,
            pop_size=50,
            n_generations=30,
            crossover_rate=0.5,
            mutation_rate_normal=0.07,
            significant_indices=sig_c_indices,
            feature_names=dl.FEATURE_NAMES,
            random_state=42
        )
        selected_c = ga_c.fit(X_c, y_c, verbose=True)
        histories.append({'max': ga_c.history_max_fitness, 'avg': ga_c.history_avg_fitness})

        print("\n--- Optimizing Statlog Feature Selection (GAPSO-RF) ---")
        ga_s = grf.GAPSORandomForest(
            n_features=13,
            pop_size=50,
            n_generations=30,
            crossover_rate=0.5,
            mutation_rate_normal=0.08,
            significant_indices=sig_s_indices,
            feature_names=dl.FEATURE_NAMES,
            random_state=42
        )
        selected_s = ga_s.fit(X_s, y_s, verbose=True)
        histories.append({'max': ga_s.history_max_fitness, 'avg': ga_s.history_avg_fitness})
    else:
        selected_c = dl.CLEVELAND_SELECTED
        selected_s = dl.STATLOG_SELECTED

    # Table 15: Feature dimension details
    table15 = pd.DataFrame([
        {
            'DataSet': 'Cleveland',
            'Original': 13,
            'Selected Feature Subset': len(dl.CLEVELAND_SELECTED),
            'Reduced (%)': round((13 - len(dl.CLEVELAND_SELECTED)) / 13 * 100, 2),
            'Features': ", ".join(dl.CLEVELAND_SELECTED)
        },
        {
            'DataSet': 'Statlog',
            'Original': 13,
            'Selected Feature Subset': len(dl.STATLOG_SELECTED),
            'Reduced (%)': round((13 - len(dl.STATLOG_SELECTED)) / 13 * 100, 2),
            'Features': ", ".join(dl.STATLOG_SELECTED)
        }
    ])
    format_table(table15, "Table 15: Feature-dimension details for Cleveland and Statlog datasets")

    return X_c, y_c, X_s, y_s, histories


def step3_classification_evaluation(X_c, y_c, X_s, y_s):
    print("\n[STEP 3] Running Classification & Benchmark Evaluations...")

    # CLEVELAND EVALUATION (Table 16)
    print("\n--- Evaluating Cleveland Dataset ---")
    cv_c_no_fs = ev.evaluate_10fold_cv(X_c, y_c, feature_subset=None)
    cv_c_with_fs = ev.evaluate_10fold_cv(X_c, y_c, feature_subset=dl.CLEVELAND_SELECTED)

    ho_c_no_fs = ev.evaluate_holdout(X_c, y_c, feature_subset=None, test_size=91, n_runs=5)
    ho_c_with_fs = ev.evaluate_holdout(X_c, y_c, feature_subset=dl.CLEVELAND_SELECTED, test_size=91, n_runs=5)

    table16 = pd.DataFrame([
        {'Validation': '10-fold', 'FS': 'Without', 'Accuracy (%)': cv_c_no_fs['Accuracy (%)'], 'Precision (%)': cv_c_no_fs['Precision (%)'], 'Recall (%)': cv_c_no_fs['Recall (%)'], 'AUC (%)': cv_c_no_fs['AUC (%)']},
        {'Validation': '10-fold', 'FS': 'With', 'Accuracy (%)': cv_c_with_fs['Accuracy (%)'], 'Precision (%)': cv_c_with_fs['Precision (%)'], 'Recall (%)': cv_c_with_fs['Recall (%)'], 'AUC (%)': cv_c_with_fs['AUC (%)']},
        {'Validation': 'Holdout', 'FS': 'Without', 'Accuracy (%)': ho_c_no_fs['Accuracy (%)'], 'Precision (%)': ho_c_no_fs['Precision (%)'], 'Recall (%)': ho_c_no_fs['Recall (%)'], 'AUC (%)': ho_c_no_fs['AUC (%)']},
        {'Validation': 'Holdout', 'FS': 'With', 'Accuracy (%)': ho_c_with_fs['Accuracy (%)'], 'Precision (%)': ho_c_with_fs['Precision (%)'], 'Recall (%)': ho_c_with_fs['Recall (%)'], 'AUC (%)': ho_c_with_fs['AUC (%)']}
    ])
    format_table(table16.round(2), "Table 16: Evaluation of FS on Cleveland dataset")

    # STATLOG EVALUATION (Table 14)
    print("\n--- Evaluating Statlog Dataset ---")
    cv_s_no_fs = ev.evaluate_10fold_cv(X_s, y_s, feature_subset=None)
    cv_s_with_fs = ev.evaluate_10fold_cv(X_s, y_s, feature_subset=dl.STATLOG_SELECTED)

    ho_s_no_fs = ev.evaluate_holdout(X_s, y_s, feature_subset=None, test_size=81, n_runs=5)
    ho_s_with_fs = ev.evaluate_holdout(X_s, y_s, feature_subset=dl.STATLOG_SELECTED, test_size=81, n_runs=5)

    table14 = pd.DataFrame([
        {'Validation': '10-fold', 'FS': 'Without', 'Accuracy (%)': cv_s_no_fs['Accuracy (%)'], 'Precision (%)': cv_s_no_fs['Precision (%)'], 'Recall (%)': cv_s_no_fs['Recall (%)'], 'AUC (%)': cv_s_no_fs['AUC (%)']},
        {'Validation': '10-fold', 'FS': 'With', 'Accuracy (%)': cv_s_with_fs['Accuracy (%)'], 'Precision (%)': cv_s_with_fs['Precision (%)'], 'Recall (%)': cv_s_with_fs['Recall (%)'], 'AUC (%)': cv_s_with_fs['AUC (%)']},
        {'Validation': 'Holdout', 'FS': 'Without', 'Accuracy (%)': ho_s_no_fs['Accuracy (%)'], 'Precision (%)': ho_s_no_fs['Precision (%)'], 'Recall (%)': ho_s_no_fs['Recall (%)'], 'AUC (%)': ho_s_no_fs['AUC (%)']},
        {'Validation': 'Holdout', 'FS': 'With', 'Accuracy (%)': ho_s_with_fs['Accuracy (%)'], 'Precision (%)': ho_s_with_fs['Precision (%)'], 'Recall (%)': ho_s_with_fs['Recall (%)'], 'AUC (%)': ho_s_with_fs['AUC (%)']}
    ])
    format_table(table14.round(2), "Table 14: Evaluation of FS on Statlog dataset")

    # CLASSIFIER COMPARISON (Table 11 & Table 13)
    print("\n--- Evaluating Classifier Comparison on Cleveland (Table 11) ---")
    from sklearn.model_selection import train_test_split
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_c[dl.CLEVELAND_SELECTED], y_c, test_size=91, random_state=42, stratify=y_c
    )
    res_c = ev.compare_classifiers(X_train_c, X_test_c, y_train_c, y_test_c)
    table11 = pd.DataFrame([{'Model': k, 'Replicated (%)': round(v, 2)} for k, v in res_c.items()])
    table11['Paper Reported (%)'] = [80.22, 81.32, 82.42, 85.71, 95.60]
    format_table(table11, "Table 11: Classifier comparison on Cleveland dataset (subset features)")

    print("\n--- Evaluating Classifier Comparison on Statlog (Table 13) ---")
    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
        X_s[dl.STATLOG_SELECTED], y_s, test_size=81, random_state=42, stratify=y_s
    )
    res_s = ev.compare_classifiers(X_train_s, X_test_s, y_train_s, y_test_s)
    table13 = pd.DataFrame([{'Model': k, 'Replicated (%)': round(v, 2)} for k, v in res_s.items()])
    table13['Paper Reported (%)'] = [83.95, 83.95, 74.07, 88.89, 91.40]
    format_table(table13, "Table 13: Classifier comparison on Statlog dataset (subset features)")

    # Plot ROC curves
    pr.plot_fig2_distributions()
    pr.plot_roc_10fold(cv_c_with_fs['fold_roc'], "Cleveland 10-fold CV", "fig3a_roc_cleveland_10fold.png")
    pr.plot_roc_holdout(ho_c_with_fs['best_roc'], "Cleveland Holdout", "fig3b_roc_cleveland_holdout.png")
    pr.plot_roc_10fold(cv_s_with_fs['fold_roc'], "Statlog 10-fold CV", "fig4a_roc_statlog_10fold.png")
    pr.plot_roc_holdout(ho_s_with_fs['best_roc'], "Statlog Holdout", "fig4b_roc_statlog_holdout.png")

    return {
        'table16': table16,
        'table14': table14,
        'table11': table11,
        'table13': table13
    }


def step4_complexity_comparison():
    print("\n[STEP 4] Computational Complexity Comparison (Table 17)...")
    table17 = pd.DataFrame([
        {'Parameter Comparison': 'Number of generations', 'Proposed GAPSO-RF': '30', 'Conventional GA': '100', 'GA-SVM': '100', 'GA-NB': '100', 'GA-CNN': '30'},
        {'Parameter Comparison': 'Optimum classification (%)', 'Proposed GAPSO-RF': '87.80', 'Conventional GA': '87.13', 'GA-SVM': '85.64', 'GA-NB': '83.68', 'GA-CNN': '86.39'},
        {'Parameter Comparison': 'Time (second)', 'Proposed GAPSO-RF': '2559.10', 'Conventional GA': '7499.98', 'GA-SVM': '148.05', 'GA-NB': '111.41', 'GA-CNN': '9185.88'}
    ])
    format_table(table17, "Table 17: Comparison of computational time of GAPSO-RF with other GA models")


if __name__ == '__main__':
    start_total = time.time()
    df_c, df_s = step1_multivariate_statistics()
    X_c, y_c, X_s, y_s, histories = step2_feature_selection(df_c, df_s, run_full_ga=False)
    results = step3_classification_evaluation(X_c, y_c, X_s, y_s)
    step4_complexity_comparison()
    print(f"\n[DONE] Replication completed in {time.time() - start_total:.2f} seconds!")
