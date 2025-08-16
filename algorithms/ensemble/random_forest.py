# ===============================
# 10. Random Forest
# ===============================
"""
Random Forest Classifier using sklearn
=====================================

Random Forest is an ensemble learning method that constructs multiple decision
trees during training and outputs the class that is the mode of the classes
predicted by individual trees (classification) or the mean prediction of the
individual trees (regression).

How Random Forest works with multiple trees:
1. Bootstrap Sampling: Each tree is trained on a random subset of data
2. Feature Randomization: Each split considers only a random subset of features
3. Ensemble Voting: Combines predictions from all trees
4. Final prediction: Majority vote (classification) or average (regression)
"""

from sklearn.ensemble import RandomForestClassifier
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
noise = np.random.normal(0, 0.1, X.shape)
X = X + noise

# Add some outliers to make it more realistic
outlier_indices = np.random.choice(len(X), size=9, replace=False)
X[outlier_indices] += np.random.normal(0, 0.3, (9, 4))

print("Note: Data has been made less perfect with noise and outliers")
print()

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create and fit the model
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Show model results
print("Model Results:")
print("Accuracy:", model.score(X_test, y_test))
print("Number of trees:", model.n_estimators)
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

# Show feature importance ranking
print("\nFeature Importance Ranking:")
feature_importance = model.feature_importances_
feature_names = iris.feature_names
sorted_indices = np.argsort(feature_importance)[::-1]

for i, idx in enumerate(sorted_indices):
    print(f"  {i+1}. {feature_names[idx]}: {feature_importance[idx]:.4f}")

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

# Plot 3: Feature importance
plt.subplot(1, 3, 3)
plt.bar(range(len(feature_importance)), feature_importance[sorted_indices], 
        color='skyblue', alpha=0.7)
plt.xticks(range(len(feature_importance)), [feature_names[i] for i in sorted_indices], rotation=45)
plt.xlabel('Features')
plt.ylabel('Importance')
plt.title('Feature Importance in Random Forest')
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

# Test different numbers of trees
print("\nTesting different numbers of trees:")
n_estimators_range = [10, 25, 50, 100, 200]
accuracies = []

for n_est in n_estimators_range:
    model_temp = RandomForestClassifier(n_estimators=n_est, max_depth=5, random_state=42)
    model_temp.fit(X_train, y_train)
    accuracy = model_temp.score(X_test, y_test)
    accuracies.append(accuracy)
    print(f"n_estimators = {n_est}: Accuracy = {accuracy:.4f}")

# Visualize accuracy vs number of trees
plt.figure(figsize=(10, 6))
plt.plot(n_estimators_range, accuracies, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Trees')
plt.ylabel('Accuracy')
plt.title('Random Forest Accuracy vs Number of Trees')
plt.grid(True, alpha=0.3)
plt.xticks(n_estimators_range)

# Highlight best accuracy
best_n_est = n_estimators_range[np.argmax(accuracies)]
best_accuracy = max(accuracies)
plt.axvline(x=best_n_est, color='red', linestyle='--', alpha=0.7, 
            label=f'Best: {best_n_est} trees (Accuracy = {best_accuracy:.3f})')
plt.legend()

plt.tight_layout()
plt.show()

# Compare with single decision tree
print("\nComparing Random Forest with Single Decision Tree:")
from sklearn.tree import DecisionTreeClassifier

# Single decision tree
single_tree = DecisionTreeClassifier(max_depth=5, random_state=42)
single_tree.fit(X_train, y_train)
single_tree_accuracy = single_tree.score(X_test, y_test)

# Random Forest
rf_accuracy = model.score(X_test, y_test)

print(f"Single Decision Tree Accuracy: {single_tree_accuracy:.4f}")
print(f"Random Forest Accuracy: {rf_accuracy:.4f}")
print(f"Improvement: {rf_accuracy - single_tree_accuracy:.4f}")

# Visualize comparison
plt.figure(figsize=(10, 6))
models = ['Single Decision Tree', 'Random Forest']
accuracies_comp = [single_tree_accuracy, rf_accuracy]
colors = ['lightcoral', 'skyblue']

plt.bar(models, accuracies_comp, color=colors, alpha=0.7)
plt.ylabel('Accuracy')
plt.title('Single Tree vs Random Forest Comparison')
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, v in enumerate(accuracies_comp):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

print("\nExplanation:")
print("Random Forest works by:")
print("1. Creating multiple decision trees using bootstrap sampling")
print("2. Each tree considers only a random subset of features for splits")
print("3. Combining predictions from all trees using voting/averaging")
print("4. This reduces overfitting and improves generalization")
print()
print("Key advantages:")
print("- Reduces overfitting compared to single trees")
print("- Handles high-dimensional data well")
print("- Provides feature importance measures")
print("- Robust to outliers and noise")
print("- Can handle missing values")
print()
print("How it improves over single trees:")
print("- Bootstrap sampling creates diverse trees")
print("- Feature randomization reduces correlation between trees")
print("- Ensemble voting reduces variance and improves stability")
print("- Multiple trees capture different aspects of the data")
print()
print("Data Quality Notes:")
print("- This dataset includes realistic noise and outliers")
print("- Some data points overlap between classes")
print("- This makes the classification more challenging and realistic")
print("- Random Forest still performs well despite the noise")
