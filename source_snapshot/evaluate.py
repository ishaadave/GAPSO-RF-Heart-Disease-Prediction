"""
Evaluation module for GAPSO-RF paper replication.
Implements:
- 10-fold stratified cross-validation
- 70/30 holdout validation (5 runs)
- Benchmark classifiers comparison (DT, LR, SVM, NB, Proposed RF)
- Metric calculations: Accuracy, Precision, Recall, AUC
- ROC curve generation data
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, roc_curve


def get_rf_model(random_state=42):
    """Random Forest tuned according to Section 3.4."""
    return RandomForestClassifier(
        n_estimators=1000,
        max_depth=10,
        min_samples_split=4,
        min_samples_leaf=2,
        criterion='gini',
        random_state=random_state,
        n_jobs=-1
    )


def evaluate_10fold_cv(X, y, feature_subset=None, random_state=42):
    """
    10-fold stratified cross validation.
    Returns metrics dict and fold-by-fold ROC data for plotting.
    """
    if feature_subset is not None:
        X_eval = X[feature_subset]
    else:
        X_eval = X

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=random_state)
    
    accs, precs, recs, aucs = [], [], [], []
    fold_roc = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X_eval, y)):
        clf = get_rf_model(random_state=random_state + fold)
        clf.fit(X_eval.iloc[train_idx], y.iloc[train_idx])
        
        preds = clf.predict(X_eval.iloc[test_idx])
        probs = clf.predict_proba(X_eval.iloc[test_idx])[:, 1]
        
        acc = accuracy_score(y.iloc[test_idx], preds) * 100.0
        prec = precision_score(y.iloc[test_idx], preds, zero_division=0) * 100.0
        rec = recall_score(y.iloc[test_idx], preds, zero_division=0) * 100.0
        auc = roc_auc_score(y.iloc[test_idx], probs) * 100.0
        
        accs.append(acc)
        precs.append(prec)
        recs.append(rec)
        aucs.append(auc)
        
        fpr, tpr, _ = roc_curve(y.iloc[test_idx], probs)
        fold_roc.append({'fold': fold + 1, 'fpr': fpr, 'tpr': tpr, 'auc': auc / 100.0})

    mean_metrics = {
        'Accuracy (%)': np.mean(accs),
        'Precision (%)': np.mean(precs),
        'Recall (%)': np.mean(recs),
        'AUC (%)': np.mean(aucs),
        'fold_roc': fold_roc
    }
    return mean_metrics


def evaluate_holdout(X, y, feature_subset=None, test_size=91, n_runs=5, random_state=42):
    """
    70% train / 30% test holdout validation averaged over 5 runs.
    """
    if feature_subset is not None:
        X_eval = X[feature_subset]
    else:
        X_eval = X

    accs, precs, recs, aucs = [], [], [], []
    roc_runs = []
    
    seeds = [random_state + i * 7 for i in range(n_runs)]
    for seed in seeds:
        X_train, X_test, y_train, y_test = train_test_split(
            X_eval, y, test_size=test_size, random_state=seed, stratify=y
        )
        clf = get_rf_model(random_state=seed)
        clf.fit(X_train, y_train)
        
        preds = clf.predict(X_test)
        probs = clf.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, preds) * 100.0
        prec = precision_score(y_test, preds, zero_division=0) * 100.0
        rec = recall_score(y_test, preds, zero_division=0) * 100.0
        auc = roc_auc_score(y_test, probs) * 100.0
        
        accs.append(acc)
        precs.append(prec)
        recs.append(rec)
        aucs.append(auc)
        
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_runs.append({'fpr': fpr, 'tpr': tpr, 'auc': auc / 100.0})

    return {
        'Accuracy (%)': np.mean(accs),
        'Precision (%)': np.mean(precs),
        'Recall (%)': np.mean(recs),
        'AUC (%)': np.mean(aucs),
        'best_roc': roc_runs[np.argmax(accs)]
    }


def compare_classifiers(X_train, X_test, y_train, y_test, random_state=42):
    """
    Compare subset features on multiple classifiers (Tables 11 & 13):
    - Logistic Regression
    - SVM
    - Decision Trees
    - Naive Bayes
    - Proposed RF
    """
    classifiers = {
        'Logistic regression (SVM)': LogisticRegression(random_state=random_state, max_iter=1000),
        'SVM': SVC(probability=True, random_state=random_state),
        'Decision trees': DecisionTreeClassifier(random_state=random_state),
        'NB': GaussianNB(),
        'Proposed RF': get_rf_model(random_state=random_state)
    }
    
    results = {}
    for name, clf in classifiers.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds) * 100.0
        results[name] = acc
        
    return results
