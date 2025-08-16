# ===============================
# 7. K-Means Clustering
# ===============================
"""
K-Means Clustering using sklearn
================================

K-Means Clustering is an unsupervised learning algorithm that groups data points
into k clusters based on their similarity. It works by iteratively assigning
points to the nearest cluster center and updating the centers.

How clustering works:
1. Choose k initial cluster centers randomly
2. Assign each data point to the nearest center
3. Update centers by computing mean of assigned points
4. Repeat steps 2-3 until convergence
5. Result: k clusters with data points grouped by similarity
"""

import os
# Fix for macOS threadpoolctl error
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
import numpy as np

# Generate synthetic clustering data with more noise and less perfect clusters
n_samples = 300
n_features = 2
n_clusters = 4
random_state = 42

# Create less perfect clusters with more noise and overlap
X, y_true = make_blobs(n_samples=n_samples, 
                       n_features=n_features, 
                       centers=n_clusters, 
                       cluster_std=1.5,  # Increased from 1.0 for more noise
                       random_state=random_state)

# Add some additional noise to make clusters less perfect
np.random.seed(random_state)
noise = np.random.normal(0, 0.3, X.shape)
X = X + noise

# Add some outliers to make it more realistic
outlier_indices = np.random.choice(len(X), size=10, replace=False)
X[outlier_indices] += np.random.normal(0, 1.0, (10, 2))

print("Dataset Info:")
print("Number of samples:", n_samples)
print("Number of features:", n_features)
print("Number of clusters:", n_clusters)
print("Data shape:", X.shape)
print("True cluster labels shape:", y_true.shape)
print("Note: Data has been made less perfect with noise and outliers")
print()

# Create and fit the model with n_jobs=1 to avoid threading issues
model = KMeans(n_clusters=n_clusters, random_state=random_state, n_jobs=1)
model.fit(X)

# Get clustering results
y_pred = model.labels_
cluster_centers = model.cluster_centers_
inertia = model.inertia_

# Show model results
print("Model Results:")
print("Cluster centers:")
for i, center in enumerate(cluster_centers):
    print(f"  Cluster {i}: {center}")
print(f"Inertia (Within-cluster sum of squares): {inertia:.4f}")
print(f"Number of iterations: {model.n_iter_}")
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

# Plot 2: Clustering results with centroids
plt.subplot(1, 3, 2)
for i in range(n_clusters):
    mask = y_pred == i
    plt.scatter(X[mask, 0], X[mask, 1], 
                label=f'Predicted Cluster {i}', alpha=0.7)

# Plot cluster centers (centroids) prominently
plt.scatter(cluster_centers[:, 0], cluster_centers[:, 1], 
            color='red', marker='x', s=300, linewidths=4, label='Cluster Centers (Centroids)')

plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('K-Means Clustering Results with Centroids')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Comparison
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
plt.scatter(cluster_centers[:, 0], cluster_centers[:, 1], 
            color='red', marker='x', s=300, linewidths=4, label='Centroids')

plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('True vs Predicted Clusters with Centroids')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Test different numbers of clusters
print("\nTesting different numbers of clusters:")
k_range = range(2, 11)
inertias = []
silhouette_scores = []

for k in k_range:
    model_temp = KMeans(n_clusters=k, random_state=random_state, n_jobs=1)
    model_temp.fit(X)
    inertias.append(model_temp.inertia_)
    
    if k > 1:  # Silhouette score needs at least 2 clusters
        y_temp = model_temp.labels_
        silhouette_scores.append(silhouette_score(X, y_temp))
    else:
        silhouette_scores.append(0)

# Visualize elbow method and silhouette analysis
plt.figure(figsize=(15, 5))

# Plot 1: Elbow method
plt.subplot(1, 3, 1)
plt.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.grid(True, alpha=0.3)

# Plot 2: Silhouette analysis
plt.subplot(1, 3, 2)
plt.plot(k_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Analysis for Optimal k')
plt.grid(True, alpha=0.3)

# Plot 3: Combined view
plt.subplot(1, 3, 3)
ax1 = plt.gca()
ax2 = ax1.twinx()

line1 = ax1.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8, label='Inertia')
line2 = ax2.plot(k_range, silhouette_scores, 'ro-', linewidth=2, markersize=8, label='Silhouette')

ax1.set_xlabel('Number of Clusters (k)')
ax1.set_ylabel('Inertia', color='blue')
ax2.set_ylabel('Silhouette Score', color='red')

# Combine legends
lines = line1 + line2
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='upper right')

plt.title('Combined Analysis')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\nAnalysis Results:")
print("Elbow Method: Look for the 'elbow' where inertia stops decreasing rapidly")
print("Silhouette Analysis: Higher scores indicate better clustering")
print()
print("Optimal k suggestions:")
print("- Elbow method: Look for k where adding more clusters doesn't help much")
print("- Silhouette: Choose k with highest average silhouette score")
print("- Domain knowledge: Consider what makes sense for your data")

print("\nExplanation:")
print("K-Means Clustering works by:")
print("1. Randomly initializing k cluster centers")
print("2. Assigning each point to the nearest center")
print("3. Updating centers as the mean of assigned points")
print("4. Repeating until convergence (centers stop moving)")
print()
print("Key concepts:")
print("- Cluster center: Mean position of all points in that cluster")
print("- Inertia: Sum of squared distances to cluster centers (lower is better)")
print("- Silhouette score: Measures how well-separated clusters are")
print("- Convergence: Algorithm stops when centers don't move significantly")
print()
print("Advantages: Simple, fast, works well with spherical clusters")
print("Disadvantages: Sensitive to initialization, assumes spherical clusters, needs k specified")
print()
print("Note: This dataset has been intentionally made less perfect with:")
print("- Increased cluster standard deviation (more overlap)")
print("- Additional random noise")
print("- Outliers")
print("- This creates more realistic clustering scenarios")
