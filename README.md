# Naive Bayes, Feature Selection, and PCA (From Scratch)

This repository contains the implementation of Assignment 1 for the Machine Learning course.

The project explores the performance of the Naive Bayes classifier under three scenarios:

1. Baseline model using all original features
2. Feature Selection using statistical methods
3. Dimensionality Reduction using PCA implemented from scratch

---

## Project Objectives

The goal of this assignment is to:

- Understand how the Naive Bayes classifier works
- Explore feature selection techniques
- Implement Principal Component Analysis (PCA) from scratch
- Compare the effect of feature selection and dimensionality reduction on model performance

---

## Datasets

### Dataset 1: Car Evaluation (Categorical)

Source:
UCI Machine Learning Repository

Features:
- buying
- maint
- doors
- persons
- lug_boot
- safety

Classes:
- unacc
- acc
- good
- vgood

Algorithm used:
Categorical Naive Bayes

---

### Dataset 2: Wine Dataset (Numerical)

Source:
Scikit-learn built-in dataset

Features:
13 numerical chemical analysis features of wine.

Classes:
3 wine cultivars.

Algorithm used:
Gaussian Naive Bayes

---

## Experiments

For each dataset, three experiments were conducted:

### Experiment 0 – Baseline
Train Naive Bayes using all original features.

### Experiment A – Feature Selection
Use statistical methods to select the most relevant features.

- Chi-Square test for categorical dataset
- ANOVA F-test for numerical dataset

### Experiment B – PCA (From Scratch)

Principal Component Analysis was implemented manually using NumPy.

Steps:
1. Standardize the data
2. Compute covariance matrix
3. Perform eigen decomposition
4. Sort eigenvalues
5. Select top-k principal components
6. Project the data into the reduced space

Multiple values of k were tested to find the best performance.

---

## Evaluation Metrics

Models were evaluated using:

- Accuracy
- Classification Report
- Confusion Matrix

---

## Visualizations

The project includes:

- Confusion matrices for each experiment
- Accuracy comparison bar charts
- PCA Scree plots
- PCA 2D projections (Wine dataset)
- Feature importance plots


---

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

---

