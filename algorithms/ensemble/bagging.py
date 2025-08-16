# ===============================
# 12. Bagging
# ===============================
"""
Bagging Classifier using sklearn
================================

Bagging (Bootstrap Aggregating) is an ensemble learning method that combines
multiple models trained on different bootstrap samples of the training data.

How bagging reduces variance:
1. Bootstrap Sampling: Each model is trained on a random subset of data with replacement
2. Parallel Training: All models can be trained independently
3. Aggregation: Combines predictions using voting (classification) or averaging (regression)
4. Variance Reduction: Multiple models reduce overfitting and improve stability
"""

from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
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
noise = np.random.normal(0, 0.09, X.shape)
X = X + noise

# Add some outliers to make it more realistic
outlier_indices = np.random.choice(len(X), size=7, replace=False)
X[outlier_indices] += np.random.normal(0, 0.28, (7, 4))

print("Note: Data has been made less perfect with noise and outliers")
print()

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create base estimator (Decision Tree)
base_estimator = DecisionTreeClassifier(max_depth=3, random_state=42)

# Create and fit the bagging model
model = BaggingClassifier(
    base_estimator=base_estimator,
    n_estimators=20,
    max_samples=0.8,
    max_features=0.8,
    bootstrap=True,
    random_state=42
)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Show model results
print("Model Results:")
print("Accuracy:", model.score(X_test, y_test))
print("Number of estimators:", model.n_estimators)
print("Base estimator:", type(base_estimator).__name__)
print("Max samples ratio:", model.max_samples)
print("Max features ratio:", model.max_features)
print("Bootstrap:", model.bootstrap)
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

# Plot 3: Individual estimator performance
plt.subplot(1, 3, 3)
estimator_scores = []
for i in range(min(10, len(model.estimators_))):  # Show first 10 estimators
    estimator = model.estimators_[i]
    score = estimator.score(X_test, y_test)
    estimator_scores.append(score)

plt.bar(range(1, len(estimator_scores) + 1), estimator_scores, 
        color='gold', alpha=0.7)
plt.xlabel('Estimator Number')
plt.ylabel('Individual Accuracy')
plt.title('Individual Estimator Performance')
plt.grid(True, alpha=0.3, axis='y')
plt.xticks(range(1, len(estimator_scores) + 1))

plt.tight_layout()
plt.show()

# Test different numbers of estimators
print("\nTesting different numbers of estimators:")
n_estimators_range = [5, 10, 20, 50, 100]
accuracies = []

for n_est in n_estimators_range:
    model_temp = BaggingClassifier(
        base_estimator=base_estimator,
        n_estimators=n_est,
        max_samples=0.8,
        max_features=0.8,
        bootstrap=True,
        random_state=42
    )
    model_temp.fit(X_train, y_train)
    accuracy = model_temp.score(X_test, y_test)
    accuracies.append(accuracy)
    print(f"n_estimators = {n_est}: Accuracy = {accuracy:.4f}")

# Visualize accuracy vs number of estimators
plt.figure(figsize=(10, 6))
plt.plot(n_estimators_range, accuracies, 'yo-', linewidth=2, markersize=8)
plt.xlabel('Number of Estimators')
plt.ylabel('Accuracy')
plt.title('Bagging Accuracy vs Number of Estimators')
plt.grid(True, alpha=0.3)
plt.xticks(n_estimators_range)

# Highlight best accuracy
best_n_est = n_estimators_range[np.argmax(accuracies)]
best_accuracy = max(accuracies)
plt.axvline(x=best_n_est, color='red', linestyle='--', alpha=0.7, 
            label=f'Best: {best_n_est} estimators (Accuracy = {best_accuracy:.3f})')
plt.legend()

plt.tight_layout()
plt.show()

# Compare with base estimator and other ensemble methods
print("\nComparing Bagging with other methods:")
from sklearn.ensemble import RandomForestClassifier

# Base estimator (single decision tree)
base_accuracy = base_estimator.score(X_test, y_test)

# Random Forest
rf = RandomForestClassifier(n_estimators=20, max_depth=3, random_state=42)
rf.fit(X_train, y_train)
rf_accuracy = rf.score(X_test, y_test)

# Bagging
bagging_accuracy = model.score(X_test, y_test)

print(f"Base Decision Tree Accuracy: {base_accuracy:.4f}")
print(f"Random Forest Accuracy: {rf_accuracy:.4f}")
print(f"Bagging Accuracy: {bagging_accuracy:.4f}")

# Visualize comparison
plt.figure(figsize=(10, 6))
models = ['Base Decision Tree', 'Random Forest', 'Bagging']
accuracies_comp = [base_accuracy, rf_accuracy, bagging_accuracy]
colors = ['lightcoral', 'skyblue', 'gold']

plt.bar(models, accuracies_comp, color=colors, alpha=0.7)
plt.ylabel('Accuracy')
plt.title('Algorithm Comparison')
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, v in enumerate(accuracies_comp):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# Demonstrate bootstrap sampling effect
print("\nDemonstrating bootstrap sampling effect:")
print("Original training set size:", len(X_train))

# Show sample sizes for first few estimators
for i in range(min(5, len(model.estimators_))):
    estimator = model.estimators_[i]
    # Get the sample indices used for this estimator
    sample_indices = model.estimators_samples_[i]
    unique_samples = len(np.unique(sample_indices))
    print(f"Estimator {i+1}: Used {len(sample_indices)} samples, {unique_samples} unique")

print("\nNote: Some samples may appear multiple times due to bootstrap sampling with replacement")

print("\nExplanation:")
print("Bagging works by:")
print("1. Creating multiple copies of the base estimator")
print("2. Training each estimator on a bootstrap sample of the data")
print("3. Combining predictions using voting (classification) or averaging (regression)")
print("4. This reduces variance and improves generalization")
print()
print("How it reduces variance:")
print("- Bootstrap sampling creates diverse training sets")
print("- Multiple models reduce overfitting to specific data")
print("- Ensemble voting/averaging stabilizes predictions")
print("- Parallel training allows for easy scaling")
print()
print("Key advantages:")
print("- Reduces overfitting and improves stability")
print("- Works well with unstable base estimators")
print("- Can be easily parallelized")
print("- Simple to implement and understand")
print()
print("Key parameters:")
print("- n_estimators: Number of base estimators")
print("- max_samples: Fraction of samples used for each estimator")
print("- max_features: Fraction of features used for each estimator")
print("- bootstrap: Whether to use bootstrap sampling")
print("- base_estimator: The base learning algorithm")
print()
print("Data Quality Notes:")
print("- This dataset includes realistic noise and outliers")
print("- Some data points overlap between classes")
print("- This makes the classification more challenging and realistic")
print("- Bagging still performs well despite the noise")
