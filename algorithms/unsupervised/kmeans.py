"""
K-Means Clustering Algorithm
===========================

This module implements K-Means Clustering in two ways:
1. From scratch using NumPy
2. Using scikit-learn

K-Means is an unsupervised learning algorithm that partitions data into K clusters
by minimizing the within-cluster sum of squares (WCSS). It's one of the most
popular and widely used clustering algorithms.

Mathematical Foundation:
-----------------------
K-Means aims to minimize the objective function:

J = Σᵢ₌₁ᴷ Σₓ∈Cᵢ ||x - μᵢ||²

Where:
- K is the number of clusters
- Cᵢ is the i-th cluster
- μᵢ is the centroid (mean) of cluster i
- ||x - μᵢ||² is the squared Euclidean distance

Algorithm Steps:
1. Initialize K centroids randomly
2. Assign each data point to the nearest centroid
3. Update centroids by computing the mean of assigned points
4. Repeat steps 2-3 until convergence or max iterations

Convergence Criteria:
- Centroids stop moving significantly
- Maximum number of iterations reached
- No points change cluster assignment

Real-world Applications:
-----------------------
- Customer segmentation
- Image compression and segmentation
- Document clustering
- Market research
- Anomaly detection
- Bioinformatics
- Recommendation systems
- Data preprocessing
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler
import sys
import os

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from utils.data_generator import generate_clustering_data
from utils.evaluation import plot_data


class KMeansFromScratch:
    """
    K-Means Clustering implementation from scratch.
    """
    
    def __init__(self, n_clusters=3, max_iter=100, tolerance=1e-4, random_state=None):
        """
        Initialize K-Means model.
        
        Parameters:
        -----------
        n_clusters : int
            Number of clusters to form
        max_iter : int
            Maximum number of iterations
        tolerance : float
            Tolerance for convergence
        random_state : int
            Random seed for reproducibility
        """
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.random_state = random_state
        self.centroids = None
        self.labels = None
        self.inertia = None
        self.centroid_history = []
        
    def _initialize_centroids(self, X):
        """
        Initialize centroids randomly.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature matrix
            
        Returns:
        --------
        np.ndarray : Initial centroids
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        n_samples, n_features = X.shape
        centroids = np.zeros((self.n_clusters, n_features))
        
        for i in range(self.n_clusters):
            # Randomly select a data point as initial centroid
            centroid_idx = np.random.randint(0, n_samples)
            centroids[i] = X[centroid_idx]
        
        return centroids
    
    def _assign_clusters(self, X, centroids):
        """
        Assign each data point to the nearest centroid.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature matrix
        centroids : np.ndarray
            Current centroids
            
        Returns:
        --------
        np.ndarray : Cluster assignments
        """
        n_samples = X.shape[0]
        labels = np.zeros(n_samples, dtype=int)
        
        for i in range(n_samples):
            # Calculate distances to all centroids
            distances = np.sqrt(np.sum((centroids - X[i]) ** 2, axis=1))
            # Assign to nearest centroid
            labels[i] = np.argmin(distances)
        
        return labels
    
    def _update_centroids(self, X, labels):
        """
        Update centroids based on current cluster assignments.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature matrix
        labels : np.ndarray
            Current cluster assignments
            
        Returns:
        --------
        np.ndarray : Updated centroids
        """
        n_features = X.shape[1]
        centroids = np.zeros((self.n_clusters, n_features))
        
        for i in range(self.n_clusters):
            # Get points in this cluster
            cluster_points = X[labels == i]
            
            if len(cluster_points) > 0:
                # Update centroid as mean of cluster points
                centroids[i] = np.mean(cluster_points, axis=0)
            else:
                # If cluster is empty, keep previous centroid
                centroids[i] = self.centroids[i]
        
        return centroids
    
    def _compute_inertia(self, X, labels, centroids):
        """
        Compute the within-cluster sum of squares (inertia).
        
        Parameters:
        -----------
        X : np.ndarray
            Feature matrix
        labels : np.ndarray
            Cluster assignments
        centroids : np.ndarray
            Current centroids
            
        Returns:
        --------
        float : Inertia value
        """
        inertia = 0
        for i in range(self.n_clusters):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                inertia += np.sum((cluster_points - centroids[i]) ** 2)
        return inertia
    
    def fit(self, X):
        """
        Fit the K-Means model to the data.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature matrix
            
        Returns:
        --------
        self : KMeansFromScratch
            Fitted model
        """
        # Initialize centroids
        self.centroids = self._initialize_centroids(X)
        self.centroid_history = [self.centroids.copy()]
        
        # Main clustering loop
        for iteration in range(self.max_iter):
            # Store old centroids for convergence check
            old_centroids = self.centroids.copy()
            
            # Assign points to clusters
            self.labels = self._assign_clusters(X, self.centroids)
            
            # Update centroids
            self.centroids = self._update_centroids(X, self.labels)
            
            # Store centroid history
            self.centroid_history.append(self.centroids.copy())
            
            # Check convergence
            centroid_shift = np.sqrt(np.sum((self.centroids - old_centroids) ** 2))
            if centroid_shift < self.tolerance:
                print(f"Converged after {iteration + 1} iterations")
                break
        
        # Compute final inertia
        self.inertia = self._compute_inertia(X, self.labels, self.centroids)
        
        return self
    
    def predict(self, X):
        """
        Predict cluster labels for new data.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature matrix
            
        Returns:
        --------
        np.ndarray : Predicted cluster labels
        """
        return self._assign_clusters(X, self.centroids)
    
    def fit_predict(self, X):
        """
        Fit the model and predict cluster labels.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature matrix
            
        Returns:
        --------
        np.ndarray : Cluster labels
        """
        self.fit(X)
        return self.labels


def demonstrate_kmeans():
    """
    Demonstrate K-Means Clustering with both implementations.
    """
    print("=" * 60)
    print("K-MEANS CLUSTERING DEMONSTRATION")
    print("=" * 60)
    
    # Generate synthetic clustering data
    print("\n1. Generating synthetic clustering data...")
    X, true_labels = generate_clustering_data(n_samples=300, n_features=2, n_clusters=3, 
                                            cluster_std=1.0, random_state=42)
    
    print(f"Data shape: {X.shape}")
    print(f"Number of true clusters: {len(np.unique(true_labels))}")
    
    # Visualize the original data
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    unique_labels = np.unique(true_labels)
    colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = true_labels == label
        plt.scatter(X[mask, 0], X[mask, 1], c=[colors[i]], 
                   label=f'True Cluster {label}', alpha=0.7)
    
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('Original Data with True Labels')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 1. From Scratch Implementation
    print("\n2. Training K-Means from scratch...")
    kmeans_scratch = KMeansFromScratch(n_clusters=3, max_iter=100, random_state=42)
    labels_scratch = kmeans_scratch.fit_predict(X)
    
    print(f"From Scratch - Inertia: {kmeans_scratch.inertia:.4f}")
    print(f"From Scratch - Number of iterations: {len(kmeans_scratch.centroid_history)}")
    
    # 2. Scikit-learn Implementation
    print("\n3. Training K-Means with scikit-learn...")
    kmeans_sklearn = KMeans(n_clusters=3, max_iter=100, random_state=42, n_init=10)
    labels_sklearn = kmeans_sklearn.fit_predict(X)
    
    print(f"Scikit-learn - Inertia: {kmeans_sklearn.inertia_:.4f}")
    print(f"Scikit-learn - Number of iterations: {kmeans_sklearn.n_iter_}")
    
    # Compare clustering results
    print("\n4. Clustering Results Comparison:")
    print("-" * 50)
    
    # Calculate silhouette scores
    silhouette_scratch = silhouette_score(X, labels_scratch)
    silhouette_sklearn = silhouette_score(X, labels_sklearn)
    
    # Calculate Calinski-Harabasz scores
    calinski_scratch = calinski_harabasz_score(X, labels_scratch)
    calinski_sklearn = calinski_harabasz_score(X, labels_sklearn)
    
    print(f"{'Metric':<25} {'From Scratch':<15} {'Scikit-learn':<15}")
    print("-" * 50)
    print(f"{'Inertia':<25} {kmeans_scratch.inertia:<15.4f} {kmeans_sklearn.inertia_:<15.4f}")
    print(f"{'Silhouette Score':<25} {silhouette_scratch:<15.4f} {silhouette_sklearn:<15.4f}")
    print(f"{'Calinski-Harabasz':<25} {calinski_scratch:<15.4f} {calinski_sklearn:<15.4f}")
    
    # Visualize clustering results
    plt.subplot(1, 3, 2)
    for i, label in enumerate(np.unique(labels_scratch)):
        mask = labels_scratch == label
        plt.scatter(X[mask, 0], X[mask, 1], c=[colors[i]], 
                   label=f'Cluster {label}', alpha=0.7)
    
    # Plot centroids
    plt.scatter(kmeans_scratch.centroids[:, 0], kmeans_scratch.centroids[:, 1], 
               c='red', marker='x', s=200, linewidths=3, label='Centroids')
    
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('K-Means Clustering - From Scratch')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 3)
    for i, label in enumerate(np.unique(labels_sklearn)):
        mask = labels_sklearn == label
        plt.scatter(X[mask, 0], X[mask, 1], c=[colors[i]], 
                   label=f'Cluster {label}', alpha=0.7)
    
    # Plot centroids
    plt.scatter(kmeans_sklearn.cluster_centers_[:, 0], kmeans_sklearn.cluster_centers_[:, 1], 
               c='red', marker='x', s=200, linewidths=3, label='Centroids')
    
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('K-Means Clustering - Scikit-learn')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Visualize centroid evolution
    plt.figure(figsize=(15, 5))
    
    # Plot centroid movement
    plt.subplot(1, 3, 1)
    for i in range(kmeans_scratch.n_clusters):
        centroids_i = np.array([centroids[i] for centroids in kmeans_scratch.centroid_history])
        plt.plot(centroids_i[:, 0], centroids_i[:, 1], 'o-', linewidth=2, 
                label=f'Centroid {i}', markersize=6)
    
    # Plot final data points
    for i, label in enumerate(np.unique(labels_scratch)):
        mask = labels_scratch == label
        plt.scatter(X[mask, 0], X[mask, 1], c=[colors[i]], alpha=0.3)
    
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('Centroid Evolution - From Scratch')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Test different numbers of clusters
    plt.subplot(1, 3, 2)
    k_values = range(2, 11)
    inertias_scratch = []
    inertias_sklearn = []
    silhouette_scores = []
    
    for k in k_values:
        # From scratch
        kmeans_temp = KMeansFromScratch(n_clusters=k, max_iter=100, random_state=42)
        labels_temp = kmeans_temp.fit_predict(X)
        inertias_scratch.append(kmeans_temp.inertia)
        
        # Scikit-learn
        kmeans_temp_sk = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_temp_sk = kmeans_temp_sk.fit_predict(X)
        inertias_sklearn.append(kmeans_temp_sk.inertia_)
        
        # Silhouette score
        if k > 1:
            silhouette_scores.append(silhouette_score(X, labels_temp))
        else:
            silhouette_scores.append(0)
    
    plt.plot(k_values, inertias_scratch, 'bo-', linewidth=2, label='From Scratch')
    plt.plot(k_values, inertias_sklearn, 'rs-', linewidth=2, label='Scikit-learn')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method - Inertia vs k')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot silhouette scores
    plt.subplot(1, 3, 3)
    plt.plot(k_values, silhouette_scores, 'go-', linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score vs k')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Demonstrate clustering on different data shapes
    print("\n5. Testing K-Means on different data distributions...")
    
    # Generate different types of data
    np.random.seed(42)
    
    # Circular clusters
    theta = np.linspace(0, 2*np.pi, 100)
    r1 = np.random.normal(2, 0.3, 100)
    r2 = np.random.normal(5, 0.3, 100)
    
    X_circular = np.vstack([
        np.column_stack([r1 * np.cos(theta), r1 * np.sin(theta)]),
        np.column_stack([r2 * np.cos(theta), r2 * np.sin(theta)])
    ])
    
    # Apply K-Means to circular data
    kmeans_circular = KMeansFromScratch(n_clusters=2, max_iter=100, random_state=42)
    labels_circular = kmeans_circular.fit_predict(X_circular)
    
    # Visualize different data shapes
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    for i, label in enumerate(np.unique(labels_scratch)):
        mask = labels_scratch == label
        plt.scatter(X[mask, 0], X[mask, 1], c=[colors[i]], 
                   label=f'Cluster {label}', alpha=0.7)
    
    plt.scatter(kmeans_scratch.centroids[:, 0], kmeans_scratch.centroids[:, 1], 
               c='red', marker='x', s=200, linewidths=3, label='Centroids')
    
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('K-Means on Gaussian Clusters')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    for i, label in enumerate(np.unique(labels_circular)):
        mask = labels_circular == label
        plt.scatter(X_circular[mask, 0], X_circular[mask, 1], c=[colors[i]], 
                   label=f'Cluster {label}', alpha=0.7)
    
    plt.scatter(kmeans_circular.centroids[:, 0], kmeans_circular.centroids[:, 1], 
               c='red', marker='x', s=200, linewidths=3, label='Centroids')
    
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('K-Means on Circular Clusters')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("K-Means Clustering is a powerful algorithm that:")
    print("• Partitions data into K clusters by minimizing within-cluster variance")
    print("• Is simple, fast, and scalable to large datasets")
    print("• Works well with spherical, well-separated clusters")
    print("• Requires specifying the number of clusters beforehand")
    print("• Is sensitive to initial centroid placement")
    print("• May converge to local optima")
    print("• Works best with numerical, continuous data")
    print("\nBoth implementations show similar performance, demonstrating")
    print("the correctness of our from-scratch implementation.")


if __name__ == "__main__":
    demonstrate_kmeans()
