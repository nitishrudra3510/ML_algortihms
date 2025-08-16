# ===============================
# 11. Gradient Boosting
# ===============================
"""
Gradient Boosting Classifier using sklearn
==========================================

Gradient Boosting is an ensemble learning method that builds a strong learner
by sequentially adding weak learners (typically decision trees) that correct
the errors of the previous models.

How boosting improves errors step by step:
1. Start with a simple model (e.g., constant prediction)
2. Calculate residuals (errors) from the current model
3. Train a weak learner to predict these residuals
4. Add the weak learner to the ensemble with a small weight
5. Repeat steps 2-4 until convergence
6. Final prediction is the sum of all weak learners
"""

from sklearn.ensemble import GradientBoostingClassifier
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
noise = np.random.normal(0, 0.08, X.shape)
X = X + noise

# Add some outliers to make it more realistic
outlier_indices = np.random.choice(len(X), size=8, replace=False)
X[outlier_indices] += np.random.normal(0, 0.25, (8, 4))

print("Note: Data has been made less perfect with noise and outliers")
print()

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create and fit the model
model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Show model results
print("Model Results:")
print("Accuracy:", model.score(X_test, y_test))
print("Number of estimators:", model.n_estimators)
print("Learning rate:", model.learning_rate)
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
        color='lightgreen', alpha=0.7)
plt.xticks(range(len(feature_importance)), [feature_names[i] for i in sorted_indices], rotation=45)
plt.xlabel('Features')
plt.ylabel('Importance')
plt.title('Feature Importance in Gradient Boosting')
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

# Test different numbers of estimators
print("\nTesting different numbers of estimators:")
n_estimators_range = [10, 25, 50, 100, 200]
accuracies = []

for n_est in n_estimators_range:
    model_temp = GradientBoostingClassifier(n_estimators=n_est, learning_rate=0.1, max_depth=3, random_state=42)
    model_temp.fit(X_train, y_train)
    accuracy = model_temp.score(X_test, y_test)
    accuracies.append(accuracy)
    print(f"n_estimators = {n_est}: Accuracy = {accuracy:.4f}")

# Visualize accuracy vs number of estimators
plt.figure(figsize=(10, 6))
plt.plot(n_estimators_range, accuracies, 'go-', linewidth=2, markersize=8)
plt.xlabel('Number of Estimators')
plt.ylabel('Accuracy')
plt.title('Gradient Boosting Accuracy vs Number of Estimators')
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

# Test different learning rates
print("\nTesting different learning rates:")
learning_rates = [0.01, 0.05, 0.1, 0.2, 0.5]
lr_accuracies = []

for lr in learning_rates:
    model_temp = GradientBoostingClassifier(n_estimators=100, learning_rate=lr, max_depth=3, random_state=42)
    model_temp.fit(X_train, y_train)
    accuracy = model_temp.score(X_test, y_test)
    lr_accuracies.append(accuracy)
    print(f"Learning rate = {lr}: Accuracy = {accuracy:.4f}")

# Visualize accuracy vs learning rate
plt.figure(figsize=(10, 6))
plt.plot(learning_rates, lr_accuracies, 'mo-', linewidth=2, markersize=8)
plt.xlabel('Learning Rate')
plt.ylabel('Accuracy')
plt.title('Gradient Boosting Accuracy vs Learning Rate')
plt.grid(True, alpha=0.3)
plt.xscale('log')

# Highlight best accuracy
best_lr = learning_rates[np.argmax(lr_accuracies)]
best_lr_accuracy = max(lr_accuracies)
plt.axvline(x=best_lr, color='red', linestyle='--', alpha=0.7, 
            label=f'Best: {best_lr} (Accuracy = {best_lr_accuracy:.3f})')
plt.legend()

plt.tight_layout()
plt.show()

# Compare with other algorithms
print("\nComparing Gradient Boosting with other algorithms:")
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

# Decision Tree
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)
dt_accuracy = dt.score(X_test, y_test)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X_train, y_train)
rf_accuracy = rf.score(X_test, y_test)

# Gradient Boosting
gb_accuracy = model.score(X_test, y_test)

print(f"Decision Tree Accuracy: {dt_accuracy:.4f}")
print(f"Random Forest Accuracy: {rf_accuracy:.4f}")
print(f"Gradient Boosting Accuracy: {gb_accuracy:.4f}")

# Visualize comparison
plt.figure(figsize=(10, 6))
models = ['Decision Tree', 'Random Forest', 'Gradient Boosting']
accuracies_comp = [dt_accuracy, rf_accuracy, gb_accuracy]
colors = ['lightcoral', 'skyblue', 'lightgreen']

plt.bar(models, accuracies_comp, color=colors, alpha=0.7)
plt.ylabel('Accuracy')
plt.title('Algorithm Comparison')
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, v in enumerate(accuracies_comp):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

print("\nExplanation:")
print("Gradient Boosting works by:")
print("1. Starting with a simple model (e.g., constant prediction)")
print("2. Computing residuals (errors) from the current model")
print("3. Training a weak learner to predict these residuals")
print("4. Adding the weak learner to the ensemble with a small weight")
print("5. Repeating until convergence or maximum iterations")
print()
print("How it improves errors step by step:")
print("- Each new weak learner focuses on the errors of previous models")
print("- Learning rate controls how much each weak learner contributes")
print("- Sequential training allows the model to learn from mistakes")
print("- Final prediction is the sum of all weak learners")
print()
print("Key advantages:")
print("- Often achieves state-of-the-art performance")
print("- Handles different types of data well")
print("- Provides feature importance measures")
print("- Can capture complex non-linear relationships")
print()
print("Key parameters:")
print("- n_estimators: Number of weak learners")
print("- learning_rate: How much each weak learner contributes")
print("- max_depth: Maximum depth of weak learners")
print("- subsample: Fraction of samples used for each weak learner")
print()
print("Data Quality Notes:")
print("- This dataset includes realistic noise and outliers")
print("- Some data points overlap between classes")
print("- This makes the classification more challenging and realistic")
print("- Gradient Boosting still performs well despite the noise")
