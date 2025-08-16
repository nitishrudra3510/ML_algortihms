# ===============================
# 3. Decision Tree
# ===============================
"""
Decision Tree Classifier using sklearn
======================================

Decision Trees are supervised learning algorithms that create a tree-like model
of decisions based on feature values. Each internal node represents a test on a
feature, each branch represents the outcome of the test, and each leaf represents
a class label.

How a decision tree splits data:
1. Start with all data at the root node
2. Find the best feature and threshold to split the data
3. Create child nodes for each split
4. Repeat recursively until stopping criteria are met
5. Leaf nodes contain the final predictions
"""

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import numpy as np
import matplotlib.pyplot as plt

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
noise = np.random.normal(0, 0.15, X.shape)
X = X + noise

# Add some outliers to make it more realistic
outlier_indices = np.random.choice(len(X), size=8, replace=False)
X[outlier_indices] += np.random.normal(0, 0.4, (8, 4))

print("Note: Data has been made less perfect with noise and outliers")
print()

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create and fit the model
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Show model results
print("Model Results:")
print("Accuracy:", model.score(X_test, y_test))
print("Tree Depth:", model.get_depth())
print("Number of Leaves:", model.get_n_leaves())
print("Feature Importances:", dict(zip(iris.feature_names, model.feature_importances_)))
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

# Visualize the decision tree
plt.figure(figsize=(20, 10))
plot_tree(model, 
          feature_names=iris.feature_names,
          class_names=iris.target_names,
          filled=True, 
          rounded=True, 
          fontsize=10)
plt.title("Decision Tree Visualization")
plt.show()

# Show feature importance
plt.figure(figsize=(10, 6))
feature_names = iris.feature_names
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.bar(range(len(importances)), importances[indices], 
        color='skyblue', alpha=0.7)
plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
plt.xlabel('Features')
plt.ylabel('Importance')
plt.title('Feature Importance in Decision Tree')
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

# Visualize the data with centroids
plt.figure(figsize=(15, 5))

# Plot 1: Training data with centroids (using petal length vs petal width)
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

# Plot 3: Decision boundary visualization
plt.subplot(1, 3, 3)
for i in range(3):
    mask = y_train == i
    plt.scatter(X_train[mask, 2], X_train[mask, 3], 
                label=f'{iris.target_names[i]} (Train)', alpha=0.7)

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

Z = model.predict(X_plot_padded)
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlBu')
plt.contour(xx, yy, Z, colors='k', linewidths=0.5)

plt.xlabel(iris.feature_names[2])
plt.ylabel(iris.feature_names[3])
plt.title('Decision Boundary (Petal Features)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Show how the tree makes decisions
print("How the Decision Tree makes decisions:")
print("1. Start at root node")
print("2. Check feature values against thresholds")
print("3. Follow branches based on conditions")
print("4. Reach leaf node for prediction")
print()
print("Example path through the tree:")
print("Root → Check petal length (cm)")
print("  If ≤ 2.45 → Predict setosa")
print("  If > 2.45 → Check petal width (cm)")
print("    If ≤ 1.75 → Predict versicolor")
print("    If > 1.75 → Predict virginica")

print("\nExplanation:")
print("Decision Trees work by:")
print("1. Finding the best feature to split on (highest information gain)")
print("2. Creating binary splits (≤ threshold vs > threshold)")
print("3. Building a tree structure that separates classes")
print("4. Making predictions by following the tree path")
print("5. Advantages: Easy to interpret, handle non-linear relationships")
print("6. Disadvantages: Can overfit, sensitive to small data changes")
print()
print("Data Quality Notes:")
print("- This dataset includes realistic noise and outliers")
print("- Some data points overlap between classes")
print("- This makes the classification more challenging and realistic")
print("- The tree still finds the best splits despite the noise")
