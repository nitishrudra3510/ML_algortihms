# ===============================
# 6. Support Vector Machine (SVM)
# ===============================
"""
Support Vector Machine (SVM) using sklearn
==========================================

Support Vector Machine (SVM) is a supervised learning algorithm that finds
the optimal hyperplane to separate classes in the feature space. It works
by maximizing the margin between classes.

What is a hyperplane and margin:
- Hyperplane: A decision boundary that separates classes (line in 2D, plane in 3D)
- Margin: The distance between the hyperplane and the nearest data points from each class
- SVM finds the hyperplane that maximizes this margin
- Support vectors are the data points closest to the hyperplane that define the margin
"""

from sklearn.svm import SVC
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

# For simplicity, let's use only 2 classes (0 and 1) and 2 features
X = X[y != 2, :2]  # Use only first 2 features and first 2 classes
y = y[y != 2]

# Add some noise to make the classification less perfect
np.random.seed(42)
noise = np.random.normal(0, 0.25, X.shape)
X = X + noise

# Add some outliers to make it more realistic
outlier_indices = np.random.choice(len(X), size=6, replace=False)
X[outlier_indices] += np.random.normal(0, 0.6, (6, 2))

print("Using 2 classes and 2 features with added noise")
print("Features:", iris.feature_names[:2])
print("Classes:", iris.target_names[:2])
print("Data shape:", X.shape)
print("Target shape:", y.shape)
print("Note: Data has been made less perfect with noise and outliers")
print()

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create and fit the model
model = SVC(kernel='linear', random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)
y_decision = model.decision_function(X_test)

# Show model results
print("Model Results:")
print("Classes:", model.classes_)
print("Accuracy:", model.score(X_test, y_test))
print("Number of support vectors:", len(model.support_vectors_))
print("Support vector indices:", model.support_)
print()

# Show predictions for first few samples
print("Predictions for first 5 test samples:")
for i in range(5):
    print(f"Sample {i+1}:")
    print(f"  Features: {X_test[i]}")
    print(f"  Actual class: {y_test[i]} ({iris.target_names[y_test[i]]})")
    print(f"  Predicted class: {y_pred[i]} ({iris.target_names[y_pred[i]]})")
    print(f"  Decision function value: {y_decision[i]:.4f}")
    print()

# Show classification report
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names[:2]))

# Show support vectors
print("\nSupport Vectors (data points that define the margin):")
for i, sv_idx in enumerate(model.support_):
    sv_features = X_train[sv_idx]
    sv_class = y_train[sv_idx]
    print(f"Support Vector {i+1}:")
    print(f"  Features: {sv_features}")
    print(f"  Class: {sv_class} ({iris.target_names[sv_class]})")
    print(f"  Index in training set: {sv_idx}")

# Visualize the results
import matplotlib.pyplot as plt

plt.figure(figsize=(15, 5))

# Plot 1: Training data with support vectors and centroids
plt.subplot(1, 3, 1)
for i in range(2):
    mask = y_train == i
    plt.scatter(X_train[mask, 0], X_train[mask, 1], 
                label=f'{iris.target_names[i]} (Train)', alpha=0.7)

# Highlight support vectors
plt.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1], 
            color='red', marker='s', s=100, label='Support Vectors')

# Plot centroids for each class
for i in range(2):
    mask = y_train == i
    if np.any(mask):
        centroid = np.mean(X_train[mask], axis=0)
        plt.scatter(centroid[0], centroid[1], 
                    color='green', marker='*', s=200, linewidths=3, 
                    label=f'Centroid {i}' if i == 0 else "")

plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.title('Training Data with Support Vectors and Centroids (Noisy)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Test data with predictions
plt.subplot(1, 3, 2)
for i in range(2):
    mask = y_test == i
    plt.scatter(X_test[mask, 0], X_test[mask, 1], 
                label=f'{iris.target_names[i]} (Test)', alpha=0.7)

# Highlight misclassified points
misclassified = y_test != y_pred
if np.any(misclassified):
    plt.scatter(X_test[misclassified, 0], X_test[misclassified, 1], 
                color='red', marker='x', s=100, label='Misclassified')

plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.title('Test Data with Predictions')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Decision boundary and margin with centroids
plt.subplot(1, 3, 3)
for i in range(2):
    mask = y_train == i
    plt.scatter(X_train[mask, 0], X_train[mask, 1], 
                label=f'{iris.target_names[i]} (Train)', alpha=0.7)

# Highlight support vectors
plt.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1], 
            color='red', marker='s', s=100, label='Support Vectors')

# Plot centroids
for i in range(2):
    mask = y_train == i
    if np.any(mask):
        centroid = np.mean(X_train[mask], axis=0)
        plt.scatter(centroid[0], centroid[1], 
                    color='green', marker='*', s=200, linewidths=3, 
                    label=f'Centroid {i}' if i == 0 else "")

# Create decision boundary
x_min, x_max = X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5
y_min, y_max = X_train[:, 1].min() - 0.5, X_train[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))

Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3)
plt.contour(xx, yy, Z, colors='k', linewidths=0.5)

plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.title('Decision Boundary and Margin with Centroids')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Test different kernels
print("\nTesting different SVM kernels:")
kernels = ['linear', 'rbf', 'poly']
kernel_scores = []

for kernel in kernels:
    model_temp = SVC(kernel=kernel, random_state=42)
    model_temp.fit(X_train, y_train)
    score = model_temp.score(X_test, y_test)
    kernel_scores.append(score)
    print(f"Kernel: {kernel}, Accuracy: {score:.4f}")

# Visualize kernel comparison
plt.figure(figsize=(10, 6))
plt.bar(kernels, kernel_scores, color=['skyblue', 'lightgreen', 'lightcoral'])
plt.xlabel('SVM Kernel')
plt.ylabel('Accuracy')
plt.title('SVM Performance with Different Kernels')
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, v in enumerate(kernel_scores):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

print("\nExplanation:")
print("Support Vector Machine works by:")
print("1. Finding the optimal hyperplane that separates classes")
print("2. Maximizing the margin (distance between classes)")
print("3. Using support vectors (closest points) to define the margin")
print("4. Different kernels transform data to find better separations")
print()
print("What is a hyperplane and margin:")
print("- Hyperplane: Decision boundary that separates classes")
print("- Margin: Distance between hyperplane and nearest data points")
print("- Larger margin = better generalization")
print("- Support vectors are the critical points that define the margin")
print()
print("Kernels:")
print("- Linear: Finds linear separation in original space")
print("- RBF: Transforms data to find non-linear separation")
print("- Polynomial: Uses polynomial functions for separation")
print()
print("Advantages: Effective in high dimensions, memory efficient, versatile")
print("Disadvantages: Sensitive to feature scaling, can be slow for large datasets")
print()
print("Data Quality Notes:")
print("- This dataset includes realistic noise and outliers")
print("- Some data points overlap between classes")
print("- This makes the classification more challenging and realistic")
print("- SVM still finds the optimal hyperplane despite the noise")
