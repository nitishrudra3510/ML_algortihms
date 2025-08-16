# ===============================
# 2. Logistic Regression
# ===============================
"""
Logistic Regression using sklearn
=================================

Logistic Regression is a supervised learning algorithm used for classification.
It predicts the probability of belonging to a class by using the sigmoid function
to map linear combinations to values between 0 and 1.

How it works for classification:
- Input: Features (e.g., petal length, sepal width)
- Output: Probability of belonging to a class
- Uses sigmoid function: P(class) = 1 / (1 + e^(-z)) where z = β₀ + β₁x₁ + ...
- Decision boundary: If P(class) > 0.5, predict class 1; else predict class 0
"""

from sklearn.linear_model import LogisticRegression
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
noise = np.random.normal(0, 0.2, X.shape)
X = X + noise

# Add some outliers to make it more realistic
outlier_indices = np.random.choice(len(X), size=5, replace=False)
X[outlier_indices] += np.random.normal(0, 0.5, (5, 2))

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
model = LogisticRegression(max_iter=200, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)

# Show model results
print("Model Results:")
print("Classes:", model.classes_)
print("Accuracy:", model.score(X_test, y_test))
print("Coefficients:", model.coef_[0])
print("Intercept:", model.intercept_[0])
print()

# Show predictions for first few samples
print("Predictions for first 5 test samples:")
for i in range(5):
    print(f"Sample {i+1}:")
    print(f"  Features: {X_test[i]}")
    print(f"  Actual class: {y_test[i]} ({iris.target_names[y_test[i]]})")
    print(f"  Predicted class: {y_pred[i]} ({iris.target_names[y_pred[i]]})")
    print(f"  Probabilities: Class 0: {y_pred_proba[i][0]:.3f}, Class 1: {y_pred_proba[i][1]:.3f}")
    print()

# Show classification report
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names[:2]))

# Visualize the results
import matplotlib.pyplot as plt

plt.figure(figsize=(15, 5))

# Plot 1: Training data with centroids
plt.subplot(1, 3, 1)
for i in range(2):
    mask = y_train == i
    plt.scatter(X_train[mask, 0], X_train[mask, 1], 
                label=f'{iris.target_names[i]} (Train)', alpha=0.7)

# Plot centroids for each class
for i in range(2):
    mask = y_train == i
    if np.any(mask):
        centroid = np.mean(X_train[mask], axis=0)
        plt.scatter(centroid[0], centroid[1], 
                    color='red', marker='x', s=200, linewidths=3, 
                    label=f'Centroid {i}' if i == 0 else "")

plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.title('Training Data with Centroids (Noisy)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Test data with predictions and decision boundary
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

# Plot decision boundary
x_min, x_max = X_test[:, 0].min() - 0.5, X_test[:, 0].max() + 0.5
y_min, y_max = X_test[:, 1].min() - 0.5, X_test[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))

Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlBu')
plt.contour(xx, yy, Z, colors='k', linewidths=0.5)

plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.title('Test Data with Decision Boundary')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Probability contours
plt.subplot(1, 3, 3)
for i in range(2):
    mask = y_test == i
    plt.scatter(X_test[mask, 0], X_test[mask, 1], 
                label=f'{iris.target_names[i]} (Test)', alpha=0.7)

# Plot probability contours
Z_proba = model.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1]
Z_proba = Z_proba.reshape(xx.shape)

contour = plt.contour(xx, yy, Z_proba, levels=[0.1, 0.3, 0.5, 0.7, 0.9], 
                      colors='red', linewidths=2, alpha=0.7)
plt.clabel(contour, inline=True, fontsize=10)

plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.title('Probability Contours (Class 1)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\nExplanation:")
print("Logistic Regression works by:")
print("1. Finding the best coefficients (β) that separate the classes")
print("2. Using the sigmoid function to convert linear combinations to probabilities")
print("3. Making predictions based on probability thresholds")
print("4. It's 'logistic' because it uses the logistic (sigmoid) function")
print("5. It's 'regression' because it finds coefficients, but used for classification")
print()
print("Data Quality Notes:")
print("- This dataset includes realistic noise and outliers")
print("- Some data points overlap between classes")
print("- This makes the classification more challenging and realistic")
print("- The model still finds the best decision boundary despite the noise")
