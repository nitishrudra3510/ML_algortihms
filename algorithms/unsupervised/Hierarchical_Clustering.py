# ===============================
# 8. Hierarchical Clustering
# ===============================
"""
Agglomerative Hierarchical Clustering using sklearn
==================================================

Hierarchical Clustering is an unsupervised learning algorithm that builds a
hierarchical tree of clusters. It can be either agglomerative (bottom-up)
or divisive (top-down).

Agglomerative vs Divisive clustering:
- Agglomerative: Start with individual points, merge closest clusters
- Divisive: Start with all points in one cluster, split recursively
- Agglomerative is more commonly used due to computational efficiency
"""

import os
# Fix for macOS threadpoolctl error
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
import numpy as np

# Generate synthetic clustering data with more noise and less perfect clusters
n_samples = 200
n_features = 2
n_clusters = 4
random_state = 42

# Create less perfect clusters with more noise and overlap
X, y_true = make_blobs(n_samples=n_samples, 
                       n_features=n_features, 
                       centers=n_clusters, 
                       cluster_std=1.8,  # Increased for more noise
                       random_state=random_state)

# Add some additional noise to make clusters less perfect
np.random.seed(random_state)
noise = np.random.normal(0, 0.4, X.shape)
X = X + noise

# Add some outliers to make it more realistic
outlier_indices = np.random.choice(len(X), size=8, replace=False)
X[outlier_indices] += np.random.normal(0, 1.2, (8, 2))

print("Dataset Info:")
print("Number of samples:", n_samples)
print("Number of features:", n_features)
print("Number of clusters:", n_clusters)
print("Data shape:", X.shape)
print("True cluster labels shape:", y_true.shape)
print("Note: Data has been made less perfect with noise and outliers")
print()

# Create and fit the model
model = AgglomerativeClustering(n_clusters=n_clusters)
model.fit(X)

# Get clustering results
y_pred = model.labels_

# Show model results
print("Model Results:")
print("Number of clusters:", n_clusters)
print("Cluster assignments shape:", y_pred.shape)
print("Unique cluster labels:", np.unique(y_pred))
print()

# Show cluster assignments for first few samples
print("Cluster assignments for first 10 samples:")
for i in range(10):
    print(f"Sample {i+1}: Features = {X[i]}, Assigned to Cluster {y_pred[i]}")

# Calculate silhouette score
silhouette_avg = silhouette_score(X, y_pred)
print(f"\nSilhouette Score: {silhouette_avg:.4f}")
print("(Higher is better, range: -1 to 1)")

# Visualize the results
import matplotlib.pyplot as plt

plt.figure(figsize=(15, 5))

# Plot 1: Original data with true labels
plt.subplot(1, 3, 1)
for i in range(n_clusters):
    mask = y_true == i
    plt.scatter(X[mask, 0], X[mask, 1], 
                label=f'True Cluster {i}', alpha=0.7)

plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('Original Data with True Labels (Noisy)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Clustering results
plt.subplot(1, 3, 2)
for i in range(n_clusters):
    mask = y_pred == i
    plt.scatter(X[mask, 0], X[mask, 1], 
                label=f'Predicted Cluster {i}', alpha=0.7)

# Calculate and plot centroids for each cluster
centroids = []
for i in range(n_clusters):
    mask = y_pred == i
    if np.any(mask):
        centroid = np.mean(X[mask], axis=0)
        centroids.append(centroid)
        plt.scatter(centroid[0], centroid[1], 
                    color='red', marker='x', s=300, linewidths=4, 
                    label=f'Centroid {i}' if i == 0 else "")

plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('Hierarchical Clustering Results with Centroids')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Comparison with centroids
plt.subplot(1, 3, 3)
colors = plt.cm.Set1(np.linspace(0, 1, n_clusters))

# Plot true labels
for i in range(n_clusters):
    mask = y_true == i
    plt.scatter(X[mask, 0], X[mask, 1], 
                color=colors[i], marker='o', alpha=0.7, label=f'True {i}')

# Plot predicted labels with different markers
for i in range(n_clusters):
    mask = y_pred == i
    plt.scatter(X[mask, 0], X[mask, 1], 
                color=colors[i], marker='s', alpha=0.5, s=50, label=f'Pred {i}')

# Plot centroids
centroids = np.array(centroids)
plt.scatter(centroids[:, 0], centroids[:, 1], 
            color='red', marker='x', s=300, linewidths=4, label='Centroids')

plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('True vs Predicted Clusters with Centroids')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Create dendrogram
print("\nCreating dendrogram...")
linkage_matrix = linkage(X, method='ward')

plt.figure(figsize=(12, 8))
dendrogram(linkage_matrix, 
           truncate_mode='level', 
           p=5,  # Show only last 5 levels
           leaf_font_size=10,
           show_leaf_counts=True)
plt.xlabel('Sample Index')
plt.ylabel('Distance')
plt.title('Hierarchical Clustering Dendrogram (Ward Linkage)')
plt.grid(True, alpha=0.3)
plt.show()

# Test different numbers of clusters
print("\nTesting different numbers of clusters:")
n_clusters_range = range(2, 11)
silhouette_scores = []

for n_clust in n_clusters_range:
    model_temp = AgglomerativeClustering(n_clusters=n_clust)
    model_temp.fit(X)
    y_temp = model_temp.labels_
    
    if n_clust > 1:  # Silhouette score needs at least 2 clusters
        silhouette_scores.append(silhouette_score(X, y_temp))
    else:
        silhouette_scores.append(0)

# Visualize silhouette analysis
plt.figure(figsize=(10, 6))
plt.plot(n_clusters_range, silhouette_scores, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Analysis for Optimal Number of Clusters')
plt.grid(True, alpha=0.3)
plt.xticks(n_clusters_range)

# Highlight best score
best_k = n_clusters_range[np.argmax(silhouette_scores)]
best_score = max(silhouette_scores)
plt.axvline(x=best_k, color='red', linestyle='--', alpha=0.7, 
            label=f'Best k = {best_k} (Score = {best_score:.3f})')
plt.legend()

plt.tight_layout()
plt.show()

# Test different linkage methods
print("\nTesting different linkage methods:")
linkage_methods = ['ward', 'complete', 'average', 'single']
linkage_scores = []

for method in linkage_methods:
    model_temp = AgglomerativeClustering(n_clusters=n_clusters, linkage=method)
    model_temp.fit(X)
    y_temp = model_temp.labels_
    score = silhouette_score(X, y_temp)
    linkage_scores.append(score)
    print(f"Linkage: {method}, Silhouette Score: {score:.4f}")

# Visualize linkage comparison
plt.figure(figsize=(10, 6))
plt.bar(linkage_methods, linkage_scores, color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
plt.xlabel('Linkage Method')
plt.ylabel('Silhouette Score')
plt.title('Hierarchical Clustering Performance with Different Linkage Methods')
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, v in enumerate(linkage_scores):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

print("\nAnalysis Results:")
print("Silhouette Analysis: Higher scores indicate better clustering")
print(f"Best number of clusters: {best_k} (Score: {best_score:.3f})")
print()
print("Linkage Method Comparison:")
best_method = linkage_methods[np.argmax(linkage_scores)]
best_method_score = max(linkage_scores)
print(f"Best linkage method: {best_method} (Score: {best_method_score:.3f})")

print("\nExplanation:")
print("Hierarchical Clustering works by:")
print("1. Starting with individual data points as clusters")
print("2. Finding the closest pair of clusters")
print("3. Merging them into a new cluster")
print("4. Repeating until desired number of clusters is reached")
print()
print("Agglomerative vs Divisive:")
print("- Agglomerative (Bottom-up): Start with n clusters, merge to k clusters")
print("- Divisive (Top-down): Start with 1 cluster, split to k clusters")
print("- Agglomerative is more common due to computational efficiency")
print()
print("Linkage Methods:")
print("- Ward: Minimizes variance within clusters")
print("- Complete: Uses maximum distance between clusters")
print("- Average: Uses average distance between clusters")
print("- Single: Uses minimum distance between clusters")
print()
print("Advantages: No assumptions about cluster shape, produces hierarchy")
print("Disadvantages: Computationally expensive, sensitive to noise")
print()
print("Note: This dataset has been intentionally made less perfect with:")
print("- Increased cluster standard deviation (more overlap)")
print("- Additional random noise")
print("- Outliers")
print("- This creates more realistic clustering scenarios")
