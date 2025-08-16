# ===============================
# 4. k-Nearest Neighbors (kNN)
# ===============================
"""
k-Nearest Neighbors Classifier using sklearn
============================================

k-Nearest Neighbors (kNN) is a supervised learning algorithm that classifies
objects based on the majority class of their k nearest neighbors in the feature space.
It's a non-parametric method that makes predictions based on similarity.

How kNN works with nearest points:
1. Calculate distances between the query point and all training points
2. Find the k training points with smallest distances
3. Predict the class that appears most frequently among these k neighbors
4. For regression, predict the average of the k nearest neighbors' values
"""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

# Load iris dataset
iris = load_iris()
X = iris.data
y = iris.target

print("Dataset Info:")
print("Features:", iris.feature_names)
print("Classes:", iris.target_names)
print("Data shape:", X.shape)
print("Target shape:", y.shape)
print()

# Add some noise to make the classification less perfect
np.random.seed(42)
noise = np.random.normal(0, 0.12, X.shape)
X = X + noise

# Add some outliers to make it more realistic
outlier_indices = np.random.choice(len(X), size=6, replace=False)
X[outlier_indices] += np.random.normal(0, 0.35, (6, 4))

print("Note: Data has been made less perfect with noise and outliers")
print()

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create and fit the model
k = 3  # Number of neighbors
model = KNeighborsClassifier(n_neighbors=k)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Show model results
print("Model Results:")
print("Number of neighbors (k):", k)
print("Accuracy:", model.score(X_test, y_test))
print()

# Show predictions for first few samples
print("Predictions for first 5 test samples:")
for i in range(5):
    print(f"Sample {i+1}:")
    print(f"  Features: {X_test[i]}")
    print(f"  Actual class: {y_test[i]} ({iris.target_names[y_test[i]]})")
    print(f"  Predicted class: {y_pred[i]} ({iris.target_names[y_pred[i]]})")
    print()

# Show classification report
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Demonstrate kneighbors() function
print(f"\nFinding {k} nearest neighbors for first test sample:")
query_point = X_test[0].reshape(1, -1)
distances, indices = model.kneighbors(query_point)

print(f"Query point: {query_point[0]}")
print(f"Actual class: {y_test[0]} ({iris.target_names[y_test[0]]})")
print(f"Predicted class: {y_pred[0]} ({iris.target_names[y_pred[0]]})")
print()

print("Nearest neighbors:")
for i in range(k):
    neighbor_idx = indices[0][i]
    neighbor_distance = distances[0][i]
    neighbor_class = y_train[neighbor_idx]
    print(f"  Neighbor {i+1}:")
    print(f"    Features: {X_train[neighbor_idx]}")
    print(f"    Class: {neighbor_class} ({iris.target_names[neighbor_class]})")
    print(f"    Distance: {neighbor_distance:.4f}")

# Test different k values
print(f"\nTesting different k values:")
k_values = [1, 3, 5, 7, 9]
accuracies = []

for k_val in k_values:
    model_temp = KNeighborsClassifier(n_neighbors=k_val)
    model_temp.fit(X_train, y_train)
    accuracy = model_temp.score(X_test, y_test)
    accuracies.append(accuracy)
    print(f"k = {k_val}: Accuracy = {accuracy:.4f}")

# Visualize the results
import matplotlib.pyplot as plt

plt.figure(figsize=(15, 5))

# Plot 1: Training data with centroids
plt.subplot(1, 3, 1)
for i in range(3):
    mask = y_train == i
    plt.scatter(X_train[mask, 2], X_train[mask, 3], 
                label=f'{iris.target_names[i]} (Train)', alpha=0.7)

# Plot centroids for each class
for i in range(3):
    mask = y_train == i
    if np.any(mask):
        centroid = np.mean(X_train[mask, 2:4], axis=0)
        plt.scatter(centroid[0], centroid[1], 
                    color='red', marker='x', s=200, linewidths=3, 
                    label=f'Centroid {i}' if i == 0 else "")

plt.xlabel(iris.feature_names[2])
plt.ylabel(iris.feature_names[3])
plt.title('Training Data with Centroids (Noisy)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Test data with predictions
plt.subplot(1, 3, 2)
for i in range(3):
    mask = y_test == i
    plt.scatter(X_test[mask, 2], X_test[mask, 3], 
                label=f'{iris.target_names[i]} (Test)', alpha=0.7)

# Highlight misclassified points
misclassified = y_test != y_pred
if np.any(misclassified):
    plt.scatter(X_test[misclassified, 2], X_test[misclassified, 3], 
                color='red', marker='x', s=100, label='Misclassified')

plt.xlabel(iris.feature_names[2])
plt.ylabel(iris.feature_names[3])
plt.title('Test Data with Predictions')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Accuracy vs k values
plt.subplot(1, 3, 3)
plt.plot(k_values, accuracies, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Neighbors (k)')
plt.ylabel('Accuracy')
plt.title('Accuracy vs Number of Neighbors')
plt.grid(True, alpha=0.3)
plt.xticks(k_values)

plt.tight_layout()
plt.show()

# Visualize decision boundaries for different k values
plt.figure(figsize=(15, 5))

k_visualize = [1, 3, 5]
for idx, k_val in enumerate(k_visualize):
    plt.subplot(1, 3, idx + 1)
    
    # Create and fit model
    model_temp = KNeighborsClassifier(n_neighbors=k_val)
    model_temp.fit(X_train, y_train)
    
    # Plot training data
    for i in range(3):
        mask = y_train == i
        plt.scatter(X_train[mask, 2], X_train[mask, 3], 
                    label=f'{iris.target_names[i]}', alpha=0.7)
    
    # Create decision boundary
    x_min, x_max = X_train[:, 2].min() - 0.5, X_train[:, 2].max() + 0.5
    y_min, y_max = X_train[:, 3].min() - 0.5, X_train[:, 3].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    
    # Use only the 2 features we're plotting
    X_plot = np.c_[xx.ravel(), yy.ravel()]
    # Pad with zeros for the other features
    X_plot_padded = np.zeros((X_plot.shape[0], 4))
    X_plot_padded[:, 2:4] = X_plot
    
    Z = model_temp.predict(X_plot_padded)
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlBu')
    plt.contour(xx, yy, Z, colors='k', linewidths=0.5)
    
    plt.xlabel(iris.feature_names[2])
    plt.ylabel(iris.feature_names[3])
    plt.title(f'Decision Boundary (k = {k_val})')
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\nExplanation:")
print("k-Nearest Neighbors works by:")
print("1. Storing all training data (no training phase)")
print("2. For each new point, calculating distances to all training points")
print("3. Finding the k closest training points")
print("4. Predicting based on majority class of these k neighbors")
print("5. Advantages: Simple, no training, handles non-linear boundaries")
print("6. Disadvantages: Computationally expensive, sensitive to irrelevant features")
print("7. Choice of k: Small k (noisy), Large k (smooth but may miss local patterns)")
print()
print("Data Quality Notes:")
print("- This dataset includes realistic noise and outliers")
print("- Some data points overlap between classes")
print("- This makes the classification more challenging and realistic")
print("- kNN still finds the nearest neighbors despite the noise")
