"""
k-Nearest Neighbors (kNN) Algorithm
===================================

This module implements k-Nearest Neighbors in two ways:
1. From scratch using NumPy
2. Using scikit-learn

k-Nearest Neighbors is a non-parametric, instance-based learning algorithm
that makes predictions based on the majority class or average value of the
k nearest training examples in the feature space.

Mathematical Foundation:
-----------------------
kNN is based on the principle of similarity - "similar things are near each other."

Distance Metrics:
1. Euclidean Distance: d(x,y) = √(Σ(xᵢ - yᵢ)²)
2. Manhattan Distance: d(x,y) = Σ|xᵢ - yᵢ|
3. Minkowski Distance: d(x,y) = (Σ|xᵢ - yᵢ|ᵖ)^(1/p)
4. Cosine Similarity: cos(θ) = (x·y) / (||x|| ||y||)

Algorithm Steps:
1. Calculate distance between query point and all training points
2. Sort distances in ascending order
3. Select k nearest neighbors
4. For classification: majority vote among k neighbors
5. For regression: average of k neighbors' values

Key Parameters:
- k: Number of neighbors to consider
- Distance metric: How to measure similarity
- Weighting: Whether to weight neighbors by distance

Real-world Applications:
-----------------------
- Image recognition and classification
- Recommendation systems
- Medical diagnosis
- Credit scoring
- Pattern recognition
- Anomaly detection
- Bioinformatics
"""

# 4. k-Nearest Neighbors (kNN) → Classifies based on nearest neighbors
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
model = KNeighborsClassifier(n_neighbors=3).fit(X, y)

print("Prediction for first sample:", model.predict([X[0]]))
