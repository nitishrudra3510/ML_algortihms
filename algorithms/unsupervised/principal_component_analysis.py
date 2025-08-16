# ===============================
# 9. Principal Component Analysis (PCA)
# ===============================
"""
Principal Component Analysis (PCA) using sklearn
===============================================

Principal Component Analysis (PCA) is an unsupervised learning technique used
for dimensionality reduction. It transforms high-dimensional data into a
lower-dimensional representation while preserving the most important information.

Why PCA is used for dimensionality reduction:
1. Reduces computational complexity
2. Removes redundant features
3. Helps visualize high-dimensional data
4. Reduces noise in the data
5. Speeds up machine learning algorithms
"""

from sklearn.decomposition import PCA
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
import numpy as np

# Load iris dataset
iris = load_iris()
X = iris.data
y = iris.target

print("Dataset Info:")
print("Features:", iris.feature_names)
print("Classes:", iris.target_names)
print("Original data shape:", X.shape)
print("Target shape:", y.shape)
print()

# Add some noise to make the data less perfect
np.random.seed(42)
noise = np.random.normal(0, 0.08, X.shape)
X = X + noise

# Add some outliers to make it more realistic
outlier_indices = np.random.choice(len(X), size=5, replace=False)
X[outlier_indices] += np.random.normal(0, 0.25, (5, 4))

print("Note: Data has been made less perfect with noise and outliers")
print()

# Standardize the data (important for PCA)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Standardized data:")
print("Mean:", np.mean(X_scaled, axis=0))
print("Std:", np.std(X_scaled, axis=0))
print()

# Create and fit PCA model
n_components = 2  # Reduce to 2 dimensions
pca = PCA(n_components=n_components)
X_transformed = pca.fit_transform(X_scaled)

# Show PCA results
print("PCA Results:")
print("Reduced data shape:", X_transformed.shape)
print("Explained variance ratio:", pca.explained_variance_ratio_)
print("Cumulative explained variance:", np.cumsum(pca.explained_variance_ratio_))
print("Total explained variance:", np.sum(pca.explained_variance_ratio_))
print()

# Show component loadings
print("Component Loadings (how original features contribute to each PC):")
for i in range(n_components):
    print(f"PC{i+1}:")
    for j, feature_name in enumerate(iris.feature_names):
        print(f"  {feature_name}: {pca.components_[i, j]:.4f}")
    print()

# Show first few transformed samples
print("First 5 transformed samples:")
for i in range(5):
    print(f"Sample {i+1}: Original = {X[i]}, Transformed = {X_transformed[i]}")

# Visualize the results
import matplotlib.pyplot as plt

plt.figure(figsize=(15, 5))

# Plot 1: Original data (first 2 features) with centroids
plt.subplot(1, 3, 1)
for i in range(3):
    mask = y == i
    plt.scatter(X[mask, 0], X[mask, 1], 
                label=f'{iris.target_names[i]}', alpha=0.7)

# Plot centroids for each class
for i in range(3):
    mask = y == i
    if np.any(mask):
        centroid = np.mean(X[mask, 0:2], axis=0)
        plt.scatter(centroid[0], centroid[1], 
                    color='red', marker='x', s=200, linewidths=3, 
                    label=f'Centroid {i}' if i == 0 else "")

plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.title('Original Data (First 2 Features) with Centroids (Noisy)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Transformed data with centroids
plt.subplot(1, 3, 2)
for i in range(3):
    mask = y == i
    plt.scatter(X_transformed[mask, 0], X_transformed[mask, 1], 
                label=f'{iris.target_names[i]}', alpha=0.7)

# Plot centroids for transformed data
for i in range(3):
    mask = y == i
    if np.any(mask):
        centroid = np.mean(X_transformed[mask], axis=0)
        plt.scatter(centroid[0], centroid[1], 
                    color='red', marker='x', s=200, linewidths=3, 
                    label=f'Centroid {i}' if i == 0 else "")

plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA Transformed Data with Centroids')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Explained variance
plt.subplot(1, 3, 3)
n_features = X.shape[1]
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

x_pos = np.arange(1, n_components + 1)
plt.bar(x_pos, explained_variance, alpha=0.7, label='Individual Variance')
plt.plot(x_pos, cumulative_variance, 'ro-', linewidth=2, markersize=8, label='Cumulative Variance')

plt.xlabel('Principal Component')
plt.ylabel('Explained Variance Ratio')
plt.title('Explained Variance by Principal Components')
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.xticks(x_pos)

plt.tight_layout()
plt.show()

# Test different numbers of components
print("\nTesting different numbers of components:")
n_components_range = range(1, n_features + 1)
explained_variances = []
cumulative_variances = []

for n_comp in n_components_range:
    pca_temp = PCA(n_components=n_comp)
    pca_temp.fit(X_scaled)
    explained_variances.append(pca_temp.explained_variance_ratio_)
    cumulative_variances.append(np.sum(pca_temp.explained_variance_ratio_))

# Visualize scree plot and cumulative variance
plt.figure(figsize=(15, 5))

# Plot 1: Scree plot
plt.subplot(1, 3, 1)
plt.plot(n_components_range, [np.max(var) for var in explained_variances], 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Components')
plt.ylabel('Explained Variance Ratio')
plt.title('Scree Plot (First Component Variance)')
plt.grid(True, alpha=0.3)

# Plot 2: Cumulative variance
plt.subplot(1, 3, 2)
plt.plot(n_components_range, cumulative_variances, 'ro-', linewidth=2, markersize=8)
plt.axhline(y=0.95, color='green', linestyle='--', alpha=0.7, label='95% Variance')
plt.axhline(y=0.99, color='orange', linestyle='--', alpha=0.7, label='99% Variance')

plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('Cumulative Explained Variance')
plt.grid(True, alpha=0.3)

# Plot 3: Individual component variances
plt.subplot(1, 3, 3)
for i in range(min(4, n_features)):
    variances = [var[i] if i < len(var) else 0 for var in explained_variances]
    plt.plot(n_components_range, variances, 'o-', linewidth=2, markersize=6, label=f'PC{i+1}')

plt.xlabel('Number of Components')
plt.ylabel('Explained Variance Ratio')
plt.title('Individual Component Variances')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Demonstrate reconstruction
print("\nDemonstrating data reconstruction:")
print("Original data shape:", X_scaled.shape)

# Reconstruct data using different numbers of components
for n_comp in [1, 2, 3, 4]:
    pca_temp = PCA(n_components=n_comp)
    X_transformed_temp = pca_temp.fit_transform(X_scaled)
    X_reconstructed = pca_temp.inverse_transform(X_transformed_temp)
    
    # Calculate reconstruction error
    reconstruction_error = np.mean((X_scaled - X_reconstructed) ** 2)
    explained_variance = np.sum(pca_temp.explained_variance_ratio_)
    
    print(f"\n{n_comp} component(s):")
    print(f"  Transformed shape: {X_transformed_temp.shape}")
    print(f"  Reconstructed shape: {X_reconstructed.shape}")
    print(f"  Explained variance: {explained_variance:.4f}")
    print(f"  Reconstruction error: {reconstruction_error:.6f}")

# Show feature importance in first principal component
print(f"\nFeature importance in PC1:")
pc1_loadings = pca.components_[0]
feature_importance = np.abs(pc1_loadings)
sorted_indices = np.argsort(feature_importance)[::-1]

for i, idx in enumerate(sorted_indices):
    print(f"  {i+1}. {iris.feature_names[idx]}: {pc1_loadings[idx]:.4f}")

plt.figure(figsize=(10, 6))
plt.bar(iris.feature_names, np.abs(pc1_loadings), color='skyblue', alpha=0.7)
plt.xlabel('Features')
plt.ylabel('Absolute Loading Value')
plt.title('Feature Importance in First Principal Component')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, v in enumerate(np.abs(pc1_loadings)):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

print("\nExplanation:")
print("Principal Component Analysis works by:")
print("1. Standardizing the data (mean=0, std=1)")
print("2. Computing the covariance matrix")
print("3. Finding eigenvectors (principal components) and eigenvalues")
print("4. Projecting data onto these components")
print()
print("Why PCA is used for dimensionality reduction:")
print("- Reduces computational complexity of algorithms")
print("- Removes redundant and correlated features")
print("- Helps visualize high-dimensional data in 2D/3D")
print("- Reduces noise by focusing on main variance directions")
print("- Speeds up machine learning algorithms")
print()
print("Key concepts:")
print("- Principal Components: Orthogonal directions of maximum variance")
print("- Explained Variance: How much information each component captures")
print("- Loadings: How original features contribute to each component")
print("- Reconstruction: How well we can recover original data from PCs")
print()
print("Advantages: Simple, effective, preserves variance, orthogonal components")
print("Disadvantages: Linear transformation, may lose important non-linear relationships")
print()
print("Data Quality Notes:")
print("- This dataset includes realistic noise and outliers")
print("- Some data points overlap between classes")
print("- This makes the dimensionality reduction more challenging and realistic")
print("- PCA still finds the main variance directions despite the noise")
