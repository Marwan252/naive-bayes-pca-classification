"""
PCA Implementation from Scratch using NumPy
============================================
"""

import numpy as np


class PCA_Scratch:
    """
    Principal Component Analysis implemented from scratch.

    Steps:
    1. Standardize the data (zero mean)
    2. Compute covariance matrix
    3. Compute eigenvalues and eigenvectors
    4. Sort by eigenvalues (descending)
    5. Project data onto top-k eigenvectors
    """

    def __init__(self, n_components):
        self.n_components = n_components
        self.components_ = None       # Top-k eigenvectors (principal axes)
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None

    def fit(self, X):
        """
        Fit PCA on dataset X.
        """
        X = np.array(X, dtype=float)

        # Step 1: Center the data (subtract mean)
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_

        # Step 2: Compute covariance matrix
        # cov = (X^T * X) / (n-1)
        n = X_centered.shape[0]
        cov_matrix = np.dot(X_centered.T, X_centered) / (n - 1)

        # Step 3: Compute eigenvalues and eigenvectors
        # Using numpy.linalg.eigh (optimized for symmetric matrices)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        # Step 4: Sort eigenvectors by eigenvalues in descending order
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]

        # Store all eigenvalues for scree plot
        self.all_eigenvalues_ = eigenvalues

        # Step 5: Keep top-k components
        self.components_ = eigenvectors[:, :self.n_components].T
        self.explained_variance_ = eigenvalues[:self.n_components]
        total_variance = np.sum(eigenvalues)
        self.explained_variance_ratio_ = self.explained_variance_ / total_variance
        self.all_explained_variance_ratio_ = eigenvalues / total_variance

        return self

    def transform(self, X):
        """
        Project data onto principal components.
        """
        X = np.array(X, dtype=float)
        X_centered = X - self.mean_
        return np.dot(X_centered, self.components_.T)

    def fit_transform(self, X):
        """
        Fit and transform in one step.
        """
        self.fit(X)
        return self.transform(X)
