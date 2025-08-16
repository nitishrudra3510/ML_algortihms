# ===============================
# 5. Naïve Bayes
# ===============================
"""
Naïve Bayes Classifier using sklearn
====================================

Naïve Bayes is a supervised learning algorithm based on Bayes' theorem with
an assumption of conditional independence between features. It's called "naïve"
because it assumes that all features are independent of each other given the class.

Bayes' Theorem:
P(class|features) = P(features|class) × P(class) / P(features)

Why it's "naïve":
- Assumes all features are conditionally independent given the class
- This is rarely true in real-world data (features often correlate)
- But the algorithm often works well despite this assumption
- The independence assumption simplifies calculations significantly
"""

from sklearn.naive_bayes import GaussianNB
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
outlier_indices = np.random.choice(len(X), size=7, replace=False)
X[outlier_indices] += np.random.normal(0, 0.3, (7, 4))

print("Note: Data has been made less perfect with noise and outliers")
print()

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create and fit the model
model = GaussianNB()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)

# Show model results
print("Model Results:")
print("Classes:", model.classes_)
print("Class Priors:", dict(zip(iris.target_names, model.class_prior_)))
print("Accuracy:", model.score(X_test, y_test))
print()

# Show predictions for first few samples
print("Predictions for first 5 test samples:")
for i in range(5):
    print(f"Sample {i+1}:")
    print(f"  Features: {X_test[i]}")
    print(f"  Actual class: {y_test[i]} ({iris.target_names[y_test[i]]})")
    print(f"  Predicted class: {y_pred[i]} ({iris.target_names[y_pred[i]]})")
    print(f"  Probabilities: {dict(zip(iris.target_names, y_pred_proba[i]))}")
    print()

# Show classification report
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Show class priors and feature statistics
print("\nModel Details:")
print("Class Priors (P(class)):")
for i, class_name in enumerate(iris.target_names):
    print(f"  {class_name}: {model.class_prior_[i]:.4f}")

print("\nFeature Statistics for each class:")
for i, class_name in enumerate(iris.target_names):
    print(f"\n{class_name}:")
    print(f"  Mean: {model.theta_[i]}")
    print(f"  Variance: {model.var_[i]}")

# Demonstrate probability calculation
print(f"\nProbability calculation example for first test sample:")
sample = X_test[0]
print(f"Sample features: {sample}")
print(f"Actual class: {y_test[0]} ({iris.target_names[y_test[0]]})")

# Calculate probabilities manually (simplified)
print(f"\nCalculating P(class|features) for each class:")
for i, class_name in enumerate(iris.target_names):
    # Prior probability
    prior = model.class_prior_[i]
    print(f"\n{class_name}:")
    print(f"  Prior P({class_name}) = {prior:.4f}")
    
    # Likelihood P(features|class) - simplified calculation
    likelihood = 1.0
    for j, feature_value in enumerate(sample):
        mean = model.theta_[i][j]
        var = model.var_[i][j]
        # Gaussian probability density (simplified)
        likelihood *= np.exp(-0.5 * ((feature_value - mean) ** 2) / var) / np.sqrt(2 * np.pi * var)
    
    print(f"  Likelihood P(features|{class_name}) ≈ {likelihood:.2e}")
    
    # Posterior (proportional to prior × likelihood)
    posterior = prior * likelihood
    print(f"  Posterior P({class_name}|features) ∝ {posterior:.2e}")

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

# Plot 3: Class priors
plt.subplot(1, 3, 3)
plt.bar(iris.target_names, model.class_prior_, color=['skyblue', 'lightgreen', 'lightcoral'])
plt.xlabel('Classes')
plt.ylabel('Prior Probability')
plt.title('Class Prior Probabilities')
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

# Visualize decision boundaries
plt.figure(figsize=(15, 5))

# Plot decision boundaries for different probability thresholds
thresholds = [0.3, 0.5, 0.7]
for idx, threshold in enumerate(thresholds):
    plt.subplot(1, 3, idx + 1)
    
    # Plot training data
    for i in range(3):
        mask = y_train == i
        plt.scatter(X_train[mask, 2], X_train[mask, 3], 
                    label=f'{iris.target_names[i]}', alpha=0.7)
    
    # Create decision boundary based on probability threshold
    x_min, x_max = X_train[:, 2].min() - 0.5, X_train[:, 2].max() + 0.5
    y_min, y_max = X_train[:, 3].min() - 0.5, X_train[:, 3].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    
    # Use only the 2 features we're plotting
    X_plot = np.c_[xx.ravel(), yy.ravel()]
    # Pad with zeros for the other features
    X_plot_padded = np.zeros((X_plot.shape[0], 4))
    X_plot_padded[:, 2:4] = X_plot
    
    # Get probabilities for class 1 (versicolor)
    proba = model.predict_proba(X_plot_padded)[:, 1]
    Z = (proba > threshold).astype(int)
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlBu')
    plt.contour(xx, yy, Z, colors='k', linewidths=0.5)
    
    plt.xlabel(iris.feature_names[2])
    plt.ylabel(iris.feature_names[3])
    plt.title(f'Decision Boundary (P(versicolor) > {threshold})')
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\nExplanation:")
print("Naïve Bayes works by:")
print("1. Learning P(class) from training data (class priors)")
print("2. Learning P(feature|class) for each feature and class")
print("3. Using Bayes' theorem to calculate P(class|features)")
print("4. Predicting the class with highest probability")
print()
print("Why it's 'naïve':")
print("- Assumes features are independent given the class")
print("- This simplifies calculations: P(features|class) = ∏ P(feature_i|class)")
print("- Independence assumption is rarely true in practice")
print("- But the algorithm often works well despite this limitation")
print()
print("Advantages: Fast training, handles missing data, works with small datasets")
print("Disadvantages: Independence assumption, may not capture feature interactions")
print()
print("Data Quality Notes:")
print("- This dataset includes realistic noise and outliers")
print("- Some data points overlap between classes")
print("- This makes the classification more challenging and realistic")
print("- Naïve Bayes still works despite the noise and feature correlations")
