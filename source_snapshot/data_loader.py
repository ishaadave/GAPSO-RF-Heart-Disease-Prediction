"""
Dataset loading and multivariate statistical analysis for GAPSO-RF paper replication.
Paper: 'A hybrid GA and PSO optimized approach for heart-disease prediction based on random forest'
Multimedia Tools and Applications (2022) 81:18155-18179
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import zipfile
import os

FEATURE_NAMES = [
    'Age', 'Sex', 'Cp', 'Trestbps', 'Chol', 'Fbs', 'Restecg', 
    'Thalach', 'Exang', 'Oldpeak', 'Slope', 'Ca', 'Thal'
]
ALL_COLUMNS = FEATURE_NAMES + ['Num']

CLEVELAND_SIGNIFICANT = ['Cp', 'Slope', 'Ca', 'Thal']
CLEVELAND_SELECTED = ['Cp', 'Fbs', 'Restecg', 'Exang', 'Slope', 'Ca', 'Thal']

STATLOG_SIGNIFICANT = ['Cp', 'Oldpeak', 'Slope', 'Ca']
STATLOG_SELECTED = ['Age', 'Sex', 'Cp', 'Fbs', 'Thalach', 'Exang', 'Slope', 'Ca', 'Thal']


def load_cleveland(filepath='cleveland_raw.csv'):
    """Load Cleveland dataset (303 records, 13 features + Num)."""
    df = pd.read_csv(filepath)
    df.columns = ALL_COLUMNS
    return df


def load_statlog(zip_path='statlog.dat', dat_path='heart.dat'):
    """Load Statlog dataset (270 records, 13 features + Num)."""
    if not os.path.exists(dat_path) and os.path.exists(zip_path):
        with zipfile.ZipFile(zip_path) as z:
            z.extract(dat_path)
    df = pd.read_csv(dat_path, sep=r'\s+', header=None)
    df.columns = ALL_COLUMNS
    # Map original labels: 1 -> 0 (absence), 2 -> 1 (presence)
    df['Num'] = df['Num'].map({1: 0, 2: 1})
    return df


def compute_statistics(df):
    """Compute mean and standard deviation for Num=1 and Num=0 (Tables 3 & 4)."""
    n1_df = df[df['Num'] == 1]
    n0_df = df[df['Num'] == 0]
    
    stats_n1 = pd.DataFrame({
        'Mean': n1_df[FEATURE_NAMES].mean(),
        'Std': n1_df[FEATURE_NAMES].std(ddof=1)
    })
    
    stats_n0 = pd.DataFrame({
        'Mean': n0_df[FEATURE_NAMES].mean(),
        'Std': n0_df[FEATURE_NAMES].std(ddof=1)
    })
    
    return stats_n1, stats_n0


def compute_t2_metrics(df):
    """
    Compute T2 metric for all attributes as defined in Equations (1) and (2) (Tables 5 & 6).
    Sp = ((n1 - 1)/(n1 + n0 - 2)) * S1 + ((n0 - 1)/(n1 + n0 - 2)) * S0
    T2 = (X1 - X0)^2 / [((1/n1) + (1/n0)) * Sp]
    """
    n1 = (df['Num'] == 1).sum()
    n0 = (df['Num'] == 0).sum()
    
    n1_df = df[df['Num'] == 1]
    n0_df = df[df['Num'] == 0]
    
    rows = []
    for feat in FEATURE_NAMES:
        x1 = n1_df[feat].mean()
        x0 = n0_df[feat].mean()
        s1 = n1_df[feat].std(ddof=1)
        s0 = n0_df[feat].std(ddof=1)
        
        sp = ((n1 - 1) / (n1 + n0 - 2)) * s1 + ((n0 - 1) / (n1 + n0 - 2)) * s0
        diff = x1 - x0
        t2 = (diff ** 2) / (((1.0 / n1) + (1.0 / n0)) * sp)
        
        rows.append({
            'Feature': feat,
            'Sp': sp,
            'X1-X0': diff,
            'T2': t2
        })
    return pd.DataFrame(rows)


def compute_correlation(df, feature_subset):
    """Compute correlation matrix for specific attributes (Tables 7 & 8)."""
    return df[feature_subset].corr()


def get_preprocessed_data(df):
    """
    Min-Max normalization of features to [0, 1] as defined in Equation (3).
    Returns normalized X (DataFrame) and y (Series).
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    X = pd.DataFrame(scaler.fit_transform(df[FEATURE_NAMES]), columns=FEATURE_NAMES)
    y = df['Num'].copy()
    return X, y
