"""
Assignment 1 - Dataset 1: Car Evaluation Dataset (Categorical)
===============================================================
Source: sklearn / UCI Machine Learning Repository (built-in via fetch)
All features are categorical (buying, maint, doors, persons, lug_boot, safety)
Target: car acceptability (unacc, acc, good, vgood)

Experiments:
  Exp 0 - Baseline: All features + CategoricalNB
  Exp A - Feature Selection (Chi2) + CategoricalNB
  Exp B - PCA (from scratch) + GaussianNB (on encoded features)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.feature_selection import chi2, SelectKBest
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from pca_scratch import PCA_Scratch

import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. Load Dataset (Car Evaluation from UCI)
# ─────────────────────────────────────────────
print("=" * 60)
print("DATASET 1: CAR EVALUATION (CATEGORICAL)")
print("=" * 60)

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data"

columns = [
    'buying',
    'maint',
    'doors',
    'persons',
    'lug_boot',
    'safety',
    'class'
]

df_car = pd.read_csv(url, names=columns)

print(f"\nDataset shape: {df_car.shape}")
print("\nFirst rows:")
print("=" * 60)
print(df_car.head())
print("=" * 60)

print("\nClass distribution:")
print(df_car['class'].value_counts())
print(f"Class distribution:\n{df_car['class'].value_counts()}")

# Features and target
X = df_car.drop('class', axis=1)
y = df_car['class']

le = LabelEncoder() 
y = le.fit_transform(y)
class_names = le.classes_

# Encode features using OrdinalEncoder (required for CategoricalNB)
encoder = OrdinalEncoder()
X_encoded = encoder.fit_transform(X)

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# ─────────────────────────────────────────────
# Helper: Plot Confusion Matrix
# ─────────────────────────────────────────────
def plot_confusion(cm, title, ax):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=class_names, yticklabels=class_names)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

# ─────────────────────────────────────────────
# EXPERIMENT 0: Baseline (All Features)
# ─────────────────────────────────────────────
print("\n" + "─" * 50)
print("EXPERIMENT 0: Baseline - All Features + CategoricalNB")
print("─" * 50)

nb0 = CategoricalNB()
nb0.fit(X_train, y_train)
y_pred0 = nb0.predict(X_test)

acc0 = accuracy_score(y_test, y_pred0)
cm0 = confusion_matrix(y_test, y_pred0)

print(f"Accuracy: {acc0:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred0, target_names=class_names))

# ─────────────────────────────────────────────
# EXPERIMENT A: Feature Selection (Chi2)
# ─────────────────────────────────────────────
print("\n" + "─" * 50)
print("EXPERIMENT A: Feature Selection (Chi2) + CategoricalNB")
print("─" * 50)

# Chi2 works well with categorical data — select top 4 features
selector = SelectKBest(chi2, k=4)
X_train_sel = selector.fit_transform(X_train, y_train)
X_test_sel = selector.transform(X_test)

selected_features = X.columns[selector.get_support()].tolist()
print(f"Selected features ({len(selected_features)}): {selected_features}")

nbA = CategoricalNB()
nbA.fit(X_train_sel, y_train)
y_predA = nbA.predict(X_test_sel)

accA = accuracy_score(y_test, y_predA)
cmA = confusion_matrix(y_test, y_predA)

print(f"Accuracy: {accA:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_predA, target_names=class_names))

# ─────────────────────────────────────────────
# EXPERIMENT B: PCA (from scratch) + CategoricalNB
# ─────────────────────────────────────────────
print("\n" + "─" * 50)
print("EXPERIMENT B: PCA (from scratch) + CategoricalNB")
print("─" * 50)

# Note: PCA works on numerical values — OrdinalEncoded features are used
# We try multiple k values
k_values = [2, 3, 5, 8, 10, 15]
pca_results = {}

for k in k_values:
    pca = PCA_Scratch(n_components=k)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    # CategoricalNB needs non-negative integers → shift and round
    # Instead, we use GaussianNB for PCA-transformed data
    from sklearn.naive_bayes import GaussianNB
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
fig.suptitle("Dataset 1: Car Evaluation (Categorical) — Results", fontsize=16, fontweight='bold')

# Row 1: Confusion Matrices
ax1 = fig.add_subplot(3, 3, 1)
ax2 = fig.add_subplot(3, 3, 2)
ax3 = fig.add_subplot(3, 3, 3)
plot_confusion(cm0, "Exp 0: Baseline\n(All Features)", ax1)
plot_confusion(cmA, f"Exp A: Feature Selection\n(Top 4 Chi2)", ax2)
plot_confusion(cmB, f"Exp B: PCA (k={best_k})", ax3)

# Row 2: Accuracy Bar Chart
ax4 = fig.add_subplot(3, 3, 4)
experiments = ['Baseline\n(All Features)', f'Feature Selection\n(Top 4)', f'PCA\n(k={best_k})']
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
all_ratios = best_pca.all_explained_variance_ratio_[:15]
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

plt.tight_layout()
plt.savefig('dataset1_car_results.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✓ Visualization saved.")

# Summary
print("\n" + "=" * 50)
print("SUMMARY - DATASET 1 (CAR EVALUATION)")
print("=" * 50)
print(f"{'Experiment':<35} {'Accuracy':>10}")
print("-" * 47)
print(f"{'Baseline (All 6 features)':<35} {acc0:>10.4f}")
print(f"{'Feature Selection (Top Chi2)':<35} {accA:>10.4f}")
print(f"{'PCA from scratch (k=' + str(best_k) + ')':<35} {accB:>10.4f}")
