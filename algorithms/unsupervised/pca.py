"""
Principal Component Analysis (PCA) Algorithm
===========================================

This module implements Principal Component Analysis in two ways:
1. From scratch using NumPy (Eigenvalue decomposition)
2. Using scikit-learn

PCA is a dimensionality reduction technique that transforms high-dimensional
data into a lower-dimensional representation while preserving the most
important patterns and relationships in the data.

Mathematical Foundation:
-----------------------
PCA finds the principal components (directions of maximum variance) by:

1. Centering the data: X_centered = X - μ
2. Computing covariance matrix: C = (1/n) * X_centered^T * X_centered
3. Finding eigenvalues and eigenvectors: C * v = λ * v
4. Sorting eigenvectors by eigenvalues (descending order)
5. Projecting data: X_reduced = X_centered * V_k

Where:
- X is the original data matrix (n_samples × n_features)
- μ is the mean vector
- C is the covariance matrix
- V_k contains the top k eigenvectors
- λ are the eigenvalues (variance explained)

Variance Explained:
- Total variance = Σλᵢ
- Proportion explained by component i = λᵢ / Σλᵢ
- Cumulative variance = Σᵢ₌₁ᵏ λᵢ / Σλᵢ

Real-world Applications:
-----------------------
- Image compression and denoising
- Feature extraction and selection
- Data visualization
- Noise reduction
- Pattern recognition
- Bioinformatics
- Financial data analysis
- Text mining
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_blobs, make_swiss_roll
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from utils.data_generator import generate_clustering_data


class PCAFromScratch:
    """
    Principal Component Analysis implementation from scratch.
    """
    
    def __init__(self, n_components=None):
        """
        Initialize PCA model.
        
        Parameters:
        -----------
        n_components : int, optional
            Number of components to keep. If None, keep all components.
        """
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.cumulative_variance_ratio_ = None
        
    def fit(self, X):
        """
        Fit the PCA model to the data.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature matrix of shape (n_samples, n_features)
            
        Returns:
        --------
        self : PCAFromScratch
            Fitted model
        """
        n_samples, n_features = X.shape
        
        # Determine number of components
        if self.n_components is None:
            self.n_components = min(n_samples, n_features)
        elif self.n_components > min(n_samples, n_features):
            self.n_components = min(n_samples, n_features)
        
        # 1. Center the data
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        
        # 2. Compute covariance matrix
        # Note: Using (n-1) for sample covariance
        cov_matrix = np.dot(X_centered.T, X_centered) / (n_samples - 1)
        
        # 3. Compute eigenvalues and eigenvectors
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        
        # 4. Sort eigenvalues and eigenvectors in descending order
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]
        
        # 5. Select top k components
        self.components_ = eigenvectors[:, :self.n_components]
        self.explained_variance_ = eigenvalues[:self.n_components]
        
        # 6. Compute explained variance ratios
        total_variance = np.sum(eigenvalues)
        self.explained_variance_ratio_ = self.explained_variance_ / total_variance
        self.cumulative_variance_ratio_ = np.cumsum(self.explained_variance_ratio_)
        
        return self
    
    def transform(self, X):
        """
        Apply dimensionality reduction to X.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature matrix
            
        Returns:
        --------
        np.ndarray : Transformed data
        """
        X_centered = X - self.mean_
        return np.dot(X_centered, self.components_)
    
    def fit_transform(self, X):
        """
        Fit the model and apply dimensionality reduction.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature matrix
            
        Returns:
        --------
        np.ndarray : Transformed data
        """
        self.fit(X)
        return self.transform(X)
    
    def inverse_transform(self, X_transformed):
        """
        Transform data back to its original space.
        
        Parameters:
        -----------
        X_transformed : np.ndarray
            Transformed data
            
        Returns:
        --------
        np.ndarray : Data in original space
        """
        return np.dot(X_transformed, self.components_.T) + self.mean_


def demonstrate_pca():
    """
    Demonstrate Principal Component Analysis with both implementations.
    """
    print("=" * 60)
    print("PRINCIPAL COMPONENT ANALYSIS DEMONSTRATION")
    print("=" * 60)
    
    # Generate synthetic data
    print("\n1. Generating synthetic data...")
    X, y = generate_clustering_data(n_samples=300, n_features=10, n_clusters=3, 
                                  cluster_std=1.0, random_state=42)
    
    print(f"Data shape: {X.shape}")
    print(f"Number of features: {X.shape[1]}")
    
    # Standardize the data (important for PCA)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Visualize original data (first 2 features)
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    unique_labels = np.unique(y)
    colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = y == label
        plt.scatter(X_scaled[mask, 0], X_scaled[mask, 1], c=[colors[i]], 
                   label=f'Cluster {label}', alpha=0.7)
    
    plt.xlabel('Feature 1 (Standardized)')
    plt.ylabel('Feature 2 (Standardized)')
    plt.title('Original Data - First 2 Features')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 1. From Scratch Implementation
    print("\n2. Applying PCA from scratch...")
    pca_scratch = PCAFromScratch(n_components=2)
    X_transformed_scratch = pca_scratch.fit_transform(X_scaled)
    
    print(f"From Scratch - Explained variance ratio: {pca_scratch.explained_variance_ratio_}")
    print(f"From Scratch - Cumulative variance ratio: {pca_scratch.cumulative_variance_ratio_}")
    
    # 2. Scikit-learn Implementation
    print("\n3. Applying PCA with scikit-learn...")
    pca_sklearn = PCA(n_components=2, random_state=42)
    X_transformed_sklearn = pca_sklearn.fit_transform(X_scaled)
    
    print(f"Scikit-learn - Explained variance ratio: {pca_sklearn.explained_variance_ratio_}")
    print(f"Scikit-learn - Cumulative variance ratio: {np.cumsum(pca_sklearn.explained_variance_ratio_)}")
    
    # Compare results
    print("\n4. PCA Results Comparison:")
    print("-" * 50)
    print(f"{'Metric':<30} {'From Scratch':<15} {'Scikit-learn':<15}")
    print("-" * 50)
    print(f"{'Component 1 Variance':<30} {pca_scratch.explained_variance_ratio_[0]:<15.4f} {pca_sklearn.explained_variance_ratio_[0]:<15.4f}")
    print(f"{'Component 2 Variance':<30} {pca_scratch.explained_variance_ratio_[1]:<15.4f} {pca_sklearn.explained_variance_ratio_[1]:<15.4f}")
    print(f"{'Cumulative Variance':<30} {pca_scratch.cumulative_variance_ratio_[-1]:<15.4f} {np.cumsum(pca_sklearn.explained_variance_ratio_)[-1]:<15.4f}")
    
    # Visualize transformed data
    plt.subplot(1, 3, 2)
    for i, label in enumerate(unique_labels):
        mask = y == label
        plt.scatter(X_transformed_scratch[mask, 0], X_transformed_scratch[mask, 1], 
                   c=[colors[i]], label=f'Cluster {label}', alpha=0.7)
    
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('PCA Transformed Data - From Scratch')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 3)
    for i, label in enumerate(unique_labels):
        mask = y == label
        plt.scatter(X_transformed_sklearn[mask, 0], X_transformed_sklearn[mask, 1], 
                   c=[colors[i]], label=f'Cluster {label}', alpha=0.7)
    
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('PCA Transformed Data - Scikit-learn')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Analyze explained variance
    plt.figure(figsize=(15, 5))
    
    # Scree plot
    plt.subplot(1, 3, 1)
    n_components_full = min(X_scaled.shape)
    
    # From scratch with all components
    pca_full_scratch = PCAFromScratch(n_components=n_components_full)
    pca_full_scratch.fit(X_scaled)
    
    # Scikit-learn with all components
    pca_full_sklearn = PCA(n_components=n_components_full, random_state=42)
    pca_full_sklearn.fit(X_scaled)
    
    component_indices = range(1, n_components_full + 1)
    
    plt.plot(component_indices, pca_full_scratch.explained_variance_ratio_, 'bo-', 
             linewidth=2, label='From Scratch', markersize=6)
    plt.plot(component_indices, pca_full_sklearn.explained_variance_ratio_, 'rs-', 
             linewidth=2, label='Scikit-learn', markersize=6)
    
    plt.xlabel('Principal Component')
    plt.ylabel('Explained Variance Ratio')
    plt.title('Scree Plot - Explained Variance by Component')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Cumulative variance plot
    plt.subplot(1, 3, 2)
    plt.plot(component_indices, pca_full_scratch.cumulative_variance_ratio_, 'bo-', 
             linewidth=2, label='From Scratch', markersize=6)
    plt.plot(component_indices, np.cumsum(pca_full_sklearn.explained_variance_ratio_), 'rs-', 
             linewidth=2, label='Scikit-learn', markersize=6)
    
    # Add horizontal line at 0.95 (95% variance)
    plt.axhline(y=0.95, color='green', linestyle='--', alpha=0.7, label='95% Variance')
    
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance Ratio')
    plt.title('Cumulative Variance Plot')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Compare reconstruction error
    plt.subplot(1, 3, 3)
    n_components_test = range(1, min(10, n_components_full) + 1)
    reconstruction_errors_scratch = []
    reconstruction_errors_sklearn = []
    
    for n_comp in n_components_test:
        # From scratch
        pca_temp = PCAFromScratch(n_components=n_comp)
        X_transformed_temp = pca_temp.fit_transform(X_scaled)
        X_reconstructed_temp = pca_temp.inverse_transform(X_transformed_temp)
        error_scratch = np.mean((X_scaled - X_reconstructed_temp) ** 2)
        reconstruction_errors_scratch.append(error_scratch)
        
        # Scikit-learn
        pca_temp_sk = PCA(n_components=n_comp, random_state=42)
        X_transformed_temp_sk = pca_temp_sk.fit_transform(X_scaled)
        X_reconstructed_temp_sk = pca_temp_sk.inverse_transform(X_transformed_temp_sk)
        error_sklearn = np.mean((X_scaled - X_reconstructed_temp_sk) ** 2)
        reconstruction_errors_sklearn.append(error_sklearn)
    
    plt.plot(n_components_test, reconstruction_errors_scratch, 'bo-', 
             linewidth=2, label='From Scratch', markersize=8)
    plt.plot(n_components_test, reconstruction_errors_sklearn, 'rs-', 
             linewidth=2, label='Scikit-learn', markersize=8)
    
    plt.xlabel('Number of Components')
    plt.ylabel('Mean Squared Reconstruction Error')
    plt.title('Reconstruction Error vs Components')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Demonstrate PCA on different data types
    print("\n5. Testing PCA on different data types...")
    
    # Generate Swiss roll data
    X_swiss, y_swiss = make_swiss_roll(n_samples=1000, noise=0.1, random_state=42)
    X_swiss = X_swiss[:, [0, 2]]  # Take only 2D projection
    
    # Standardize Swiss roll data
    X_swiss_scaled = StandardScaler().fit_transform(X_swiss)
    
    # Apply PCA to Swiss roll
    pca_swiss_scratch = PCAFromScratch(n_components=1)
    X_swiss_transformed_scratch = pca_swiss_scratch.fit_transform(X_swiss_scaled)
    
    pca_swiss_sklearn = PCA(n_components=1, random_state=42)
    X_swiss_transformed_sklearn = pca_swiss_sklearn.fit_transform(X_swiss_scaled)
    
    # Visualize different data types
    plt.figure(figsize=(15, 5))
    
    # Original clustering data
    plt.subplot(1, 3, 1)
    for i, label in enumerate(unique_labels):
        mask = y == label
        plt.scatter(X_transformed_scratch[mask, 0], X_transformed_scratch[mask, 1], 
                   c=[colors[i]], label=f'Cluster {label}', alpha=0.7)
    
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('PCA on Clustering Data')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Swiss roll data
    plt.subplot(1, 3, 2)
    plt.scatter(X_swiss_scaled[:, 0], X_swiss_scaled[:, 1], c=y_swiss, 
               cmap='viridis', alpha=0.7)
    plt.xlabel('Feature 1 (Standardized)')
    plt.ylabel('Feature 2 (Standardized)')
    plt.title('Swiss Roll Data')
    plt.colorbar(label='Target')
    plt.grid(True, alpha=0.3)
    
    # Swiss roll PCA
    plt.subplot(1, 3, 3)
    plt.scatter(X_swiss_transformed_scratch.flatten(), np.zeros_like(X_swiss_transformed_scratch.flatten()), 
               c=y_swiss, cmap='viridis', alpha=0.7)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2 (0)')
    plt.title('PCA on Swiss Roll (1D)')
    plt.colorbar(label='Target')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Demonstrate feature importance
    print("\n6. Analyzing feature importance...")
    
    # Get feature names (if available)
    feature_names = [f'Feature {i+1}' for i in range(X_scaled.shape[1])]
    
    # Analyze component loadings
    plt.figure(figsize=(12, 5))
    
    # Component 1 loadings
    plt.subplot(1, 2, 1)
    loadings_scratch = pca_full_scratch.components_[0, :]
    loadings_sklearn = pca_full_sklearn.components_[0, :]
    
    x_pos = np.arange(len(feature_names))
    width = 0.35
    
    plt.bar(x_pos - width/2, loadings_scratch, width, label='From Scratch', alpha=0.7)
    plt.bar(x_pos + width/2, loadings_sklearn, width, label='Scikit-learn', alpha=0.7)
    
    plt.xlabel('Features')
    plt.ylabel('Loading Value')
    plt.title('Principal Component 1 - Feature Loadings')
    plt.xticks(x_pos, feature_names, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # Component 2 loadings
    plt.subplot(1, 2, 2)
    loadings_scratch_2 = pca_full_scratch.components_[1, :]
    loadings_sklearn_2 = pca_full_sklearn.components_[1, :]
    
    plt.bar(x_pos - width/2, loadings_scratch_2, width, label='From Scratch', alpha=0.7)
    plt.bar(x_pos + width/2, loadings_sklearn_2, width, label='Scikit-learn', alpha=0.7)
    
    plt.xlabel('Features')
    plt.ylabel('Loading Value')
    plt.title('Principal Component 2 - Feature Loadings')
    plt.xticks(x_pos, feature_names, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.show()
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("Principal Component Analysis is a powerful technique that:")
    print("• Reduces dimensionality while preserving important patterns")
    print("• Finds directions of maximum variance in the data")
    print("• Is based on eigenvalue decomposition of the covariance matrix")
    print("• Provides interpretable components and explained variance")
    print("• Is sensitive to feature scaling (should standardize data)")
    print("• Can be used for visualization, compression, and denoising")
    print("• Works well with numerical, continuous data")
    print("\nBoth implementations show similar performance, demonstrating")
    print("the correctness of our from-scratch implementation.")


if __name__ == "__main__":
    demonstrate_pca()
