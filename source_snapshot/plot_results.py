"""
Plotting module to reproduce Figures 2, 3, 4, and 5 from the paper.
"""

import matplotlib.pyplot as plt
import numpy as np
import os

OUTPUT_DIR = 'plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_fig2_distributions(cleveland_counts=(138, 165), statlog_counts=(150, 120)):
    """Figure 2: Distributions for the Cleveland and Statlog datasets."""
    labels = ['Absence', 'Presence']
    x = np.arange(len(labels))
    width = 0.25

    plt.figure(figsize=(7, 6))
    rects1 = plt.bar(x - width/2, cleveland_counts, width, label='Cleveland', color='blue', edgecolor='black')
    rects2 = plt.bar(x + width/2, statlog_counts, width, label='Statlog', color='red', edgecolor='black')

    plt.ylabel('Number of Records', fontsize=11)
    plt.xticks(x, labels, fontsize=10)
    plt.ylim(0, 180)
    plt.grid(axis='y', linestyle='-', alpha=0.3)
    plt.legend(loc='upper right', frameon=True)

    # Label heights
    for rect in rects1:
        h = rect.get_height()
        plt.annotate(f'{h}', xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')
    for rect in rects2:
        h = rect.get_height()
        plt.annotate(f'{h}', xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, 'fig2_distributions.png')
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved {filepath}")


def plot_roc_10fold(fold_roc_list, title, filename):
    """Plot 10-fold ROC curves (Figures 3a and 4a)."""
    plt.figure(figsize=(7, 6))
    plt.title(f'ROC - {title}', fontsize=12)
    
    aucs = []
    for item in fold_roc_list:
        fold = item['fold']
        fpr = item['fpr']
        tpr = item['tpr']
        auc = item['auc']
        aucs.append(auc)
        plt.plot(fpr, tpr, lw=1.2, label=f"ROC fold {fold} (AUC = {auc:.2f})")

    mean_auc = np.mean(aucs)
    plt.plot([0, 1], [0, 1], linestyle='--', lw=1.5, color='gray')
    plt.plot([], [], ' ', label=f"Mean ROC (AUC = {mean_auc:.2f})")

    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('False Positive Rate', fontsize=10)
    plt.ylabel('True Positive Rate', fontsize=10)
    plt.legend(loc="lower right", fontsize=7)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved {filepath}")


def plot_roc_holdout(roc_data, title, filename):
    """Plot holdout ROC curve (Figures 3b and 4b)."""
    plt.figure(figsize=(7, 6))
    plt.title(f'ROC - {title}', fontsize=12)
    
    fpr = roc_data['fpr']
    tpr = roc_data['tpr']
    auc = roc_data['auc']
    
    plt.plot(fpr, tpr, lw=1.5, color='tab:blue', label=f"RandomForest (AUC = {auc:.2f})")
    plt.plot([0, 1], [0, 1], linestyle='--', lw=1.5, color='gray')

    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('False Positive Rate', fontsize=10)
    plt.ylabel('True Positive Rate', fontsize=10)
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved {filepath}")


def plot_fig5_convergence(histories):
    """
    Figure 5: Different hyper-parameters affecting GA efficiency.
    Four subplots:
    a) gen=50, pop=50, cr=0.5, mr=0.07
    b) gen=50, pop=50, cr=0.5, mr=-0.4 (or low/alt mr)
    c) gen=30, pop=50, cr=0.5, mr=0.07
    d) gen=30, pop=50, cr=0.5, mr=0.08
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    titles = [
        '(a) gen=50, pop=50, cr=0.5, mr=0.07',
        '(b) gen=50, pop=50, cr=0.5, mr=0.04',
        '(c) gen=30, pop=50, cr=0.5, mr=0.07',
        '(d) gen=30, pop=50, cr=0.5, mr=0.08'
    ]

    for ax, hist, title in zip(axes.flat, histories, titles):
        gens = np.arange(len(hist['max']))
        ax.plot(gens, hist['max'], color='red', lw=1.8, label='Max fitness')
        ax.plot(gens, hist['avg'], color='green', lw=1.8, label='Average fitness')
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Generation', fontsize=9)
        ax.set_ylabel('Max / Average Fitness', fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(loc='lower right', fontsize=8)

    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, 'fig5_convergence.png')
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"Saved {filepath}")
