"""
Assignment 1 - Dataset 2: Wine Dataset (Numerical)
====================================================
Experiments:
  Exp 0 - Baseline: All features + GaussianNB
  Exp A - Feature Selection + GaussianNB
  Exp B - PCA (from scratch) + GaussianNB
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import f_classif, SelectKBest
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import load_wine
from pca_scratch import PCA_Scratch
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. Load Dataset
# ─────────────────────────────────────────────
print("=" * 60)
print("DATASET 2: WINE (NUMERICAL)")
print("=" * 60)

wine = load_wine()
X_raw = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target
class_names = wine.target_names

print(f"\nDataset shape: {X_raw.shape}")
print(f"Features: {list(wine.feature_names)}")
print(f"Classes: {class_names}")
print(f"Class distribution: {np.bincount(y)}")

# Standardize features (important for PCA and GaussianNB)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# ─────────────────────────────────────────────
# Helper: Plot Confusion Matrix
# ─────────────────────────────────────────────
def plot_confusion(cm, title, ax):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax,
                xticklabels=class_names, yticklabels=class_names)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

# ─────────────────────────────────────────────
# EXPERIMENT 0: Baseline (All Features)
# ─────────────────────────────────────────────
print("\n" + "─" * 50)
print("EXPERIMENT 0: Baseline - All Features + GaussianNB")
print("─" * 50)

nb0 = GaussianNB()
nb0.fit(X_train, y_train)
y_pred0 = nb0.predict(X_test)

acc0 = accuracy_score(y_test, y_pred0)
cm0 = confusion_matrix(y_test, y_pred0)

print(f"Accuracy: {acc0:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred0, target_names=class_names))

# ─────────────────────────────────────────────
# EXPERIMENT A: Feature Selection (ANOVA F-test)
# ─────────────────────────────────────────────
print("\n" + "─" * 50)
print("EXPERIMENT A: Feature Selection (ANOVA F-test) + GaussianNB")
print("─" * 50)

# ANOVA F-test is appropriate for numerical features
selector = SelectKBest(f_classif, k=7)
X_train_sel = selector.fit_transform(X_train, y_train)
X_test_sel = selector.transform(X_test)

selected_features = X_raw.columns[selector.get_support()].tolist()
print(f"Selected features ({len(selected_features)}): {selected_features}")

nbA = GaussianNB()
nbA.fit(X_train_sel, y_train)
y_predA = nbA.predict(X_test_sel)

accA = accuracy_score(y_test, y_predA)
cmA = confusion_matrix(y_test, y_predA)

print(f"Accuracy: {accA:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_predA, target_names=class_names))

# ─────────────────────────────────────────────
# EXPERIMENT B: PCA (from scratch) + GaussianNB
# ─────────────────────────────────────────────
print("\n" + "─" * 50)
print("EXPERIMENT B: PCA (from scratch) + GaussianNB")
print("─" * 50)

k_values = [2, 3, 4, 5, 6, 8, 10]
pca_results = {}

for k in k_values:
    pca = PCA_Scratch(n_components=k)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    nbB = GaussianNB()
    nbB.fit(X_train_pca, y_train)
    y_predB = nbB.predict(X_test_pca)

    acc = accuracy_score(y_test, y_predB)
    pca_results[k] = {
        'accuracy': acc,
        'predictions': y_predB,
        'pca': pca
    }
    print(f"  k={k:2d} components → Accuracy: {acc:.4f} | "
          f"Explained Variance: {sum(pca.explained_variance_ratio_)*100:.1f}%")

best_k = max(pca_results, key=lambda k: pca_results[k]['accuracy'])
accB = pca_results[best_k]['accuracy']
y_predB_best = pca_results[best_k]['predictions']
cmB = confusion_matrix(y_test, y_predB_best)
best_pca = pca_results[best_k]['pca']

print(f"\nBest k = {best_k} → Accuracy: {accB:.4f}")
print("\nClassification Report (best k):")
print(classification_report(y_test, y_predB_best, target_names=class_names))

# ─────────────────────────────────────────────
# VISUALIZATIONS
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(20, 16))
fig.suptitle("Dataset 2: Wine (Numerical) — Results", fontsize=16, fontweight='bold')

# Row 1: Confusion Matrices
ax1 = fig.add_subplot(3, 3, 1)
ax2 = fig.add_subplot(3, 3, 2)
ax3 = fig.add_subplot(3, 3, 3)
plot_confusion(cm0, "Exp 0: Baseline\n(All Features)", ax1)
plot_confusion(cmA, f"Exp A: Feature Selection\n(Top 7 ANOVA)", ax2)
plot_confusion(cmB, f"Exp B: PCA (k={best_k})", ax3)

# Row 2: Accuracy Bar Chart
ax4 = fig.add_subplot(3, 3, 4)
experiments = ['Baseline\n(All Features)', f'Feature Selection\n(Top 7)', f'PCA\n(k={best_k})']
accuracies = [acc0, accA, accB]
colors = ['#4C72B0', '#55A868', '#C44E52']
bars = ax4.bar(experiments, accuracies, color=colors, edgecolor='black', linewidth=0.8)
ax4.set_ylim(0, 1.1)
ax4.set_ylabel('Accuracy')
ax4.set_title('Accuracy Comparison', fontweight='bold')
for bar, acc in zip(bars, accuracies):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{acc:.4f}', ha='center', va='bottom', fontweight='bold')
ax4.axhline(y=acc0, color='gray', linestyle='--', alpha=0.5, label='Baseline')
ax4.legend()

# Row 2: PCA Accuracy vs K
ax5 = fig.add_subplot(3, 3, 5)
k_list = list(pca_results.keys())
acc_list = [pca_results[k]['accuracy'] for k in k_list]
ax5.plot(k_list, acc_list, 'o-', color='#C44E52', linewidth=2, markersize=8)
ax5.axvline(x=best_k, color='gray', linestyle='--', alpha=0.7, label=f'Best k={best_k}')
ax5.set_xlabel('Number of Components (k)')
ax5.set_ylabel('Accuracy')
ax5.set_title('PCA: Accuracy vs k', fontweight='bold')
ax5.legend()
ax5.grid(True, alpha=0.3)

# Row 2: Scree Plot
ax6 = fig.add_subplot(3, 3, 6)
all_ratios = best_pca.all_explained_variance_ratio_
cumulative = np.cumsum(all_ratios)
ax6.bar(range(1, len(all_ratios)+1), all_ratios * 100, color='#4C72B0',
        alpha=0.7, label='Individual')
ax6.plot(range(1, len(all_ratios)+1), cumulative * 100, 'o-',
         color='#C44E52', linewidth=2, label='Cumulative')
ax6.axhline(y=90, color='green', linestyle='--', alpha=0.5, label='90% threshold')
ax6.set_xlabel('Principal Component')
ax6.set_ylabel('Explained Variance (%)')
ax6.set_title('Scree Plot (PCA)', fontweight='bold')
ax6.legend()
ax6.grid(True, alpha=0.3)

# Row 3: PCA 2D Visualization (first 2 components)
ax7 = fig.add_subplot(3, 3, 7)
pca_2d = PCA_Scratch(n_components=2)
X_all_pca = pca_2d.fit_transform(X_scaled)
colors_map = ['#4C72B0', '#55A868', '#C44E52']
for i, cls in enumerate(class_names):
    mask = y == i
    ax7.scatter(X_all_pca[mask, 0], X_all_pca[mask, 1],
                c=colors_map[i], label=cls, alpha=0.7, edgecolors='k', s=60)
ax7.set_xlabel('PC1')
ax7.set_ylabel('PC2')
ax7.set_title('PCA 2D Projection', fontweight='bold')
ax7.legend()

# Row 3: Feature importance from SelectKBest
ax8 = fig.add_subplot(3, 3, 8)
f_scores = selector.scores_
feature_names = wine.feature_names
sorted_idx = np.argsort(f_scores)[::-1]
ax8.bar(range(len(f_scores)), f_scores[sorted_idx], color='#4C72B0', alpha=0.8)
ax8.set_xticks(range(len(f_scores)))
ax8.set_xticklabels([feature_names[i][:8] for i in sorted_idx], rotation=45, ha='right', fontsize=8)
ax8.set_title('ANOVA F-scores (Feature Importance)', fontweight='bold')
ax8.set_ylabel('F-score')

plt.tight_layout()
plt.savefig('dataset2_wine_results.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✓ Visualization saved.")

# Summary
print("\n" + "=" * 50)
print("SUMMARY - DATASET 2 (WINE)")
print("=" * 50)
print(f"{'Experiment':<35} {'Accuracy':>10}")
print("-" * 47)
print(f"{'Baseline (All 13 features)':<35} {acc0:>10.4f}")
print(f"{'Feature Selection (Top 7 ANOVA)':<35} {accA:>10.4f}")
print(f"{'PCA from scratch (k=' + str(best_k) + ')':<35} {accB:>10.4f}")
