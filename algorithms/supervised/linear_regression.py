# ===============================
# 1. Linear Regression
# ===============================
"""
Linear Regression using sklearn
==============================

Linear Regression is a supervised learning algorithm that predicts continuous values
by finding the best-fit line through data points. It assumes a linear relationship
between input features and the target variable.

Example: Study hours vs Exam scores
- Input: Number of hours studied
- Output: Expected exam score
- Relationship: More study hours → Higher exam score (linear relationship)
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Create a less perfect dataset: study hours vs exam scores with noise
np.random.seed(42)
hours = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
base_scores = 20 + 5 * hours  # Base linear relationship

# Add realistic noise and some outliers to make it less perfect
noise = np.random.normal(0, 8, len(hours))  # Random noise
scores = base_scores + noise

# Add some outliers to make it more realistic
scores[2] += 15   # Student who studied 3 hours but got lucky
scores[7] -= 20   # Student who studied 8 hours but had a bad day
scores[12] += 25  # Student who studied 13 hours and excelled

# Ensure scores are within reasonable bounds (0-100)
scores = np.clip(scores, 0, 100)

X = hours.reshape(-1, 1)
y = scores

print("Dataset Info:")
print("Hours studied:", hours)
print("Exam scores:", np.round(scores, 1))
print("Note: Data has been made less perfect with noise and outliers")
print()

# Create and fit the model
model = LinearRegression()
model.fit(X, y)

# Make predictions
y_pred = model.predict(X)

# Show model results
print("Model Results:")
print("Coefficient (slope):", model.coef_[0])
print("Intercept:", model.intercept_)
print("R² Score:", model.score(X, y))
print()

# Show predictions
print("Predictions:")
for i in range(len(X)):
    print(f"Hours: {X[i][0]}, Actual: {y[i]:.1f}, Predicted: {y_pred[i]:.1f}")

# Predict for new data
new_hours = np.array([[16], [17], [18]])
new_predictions = model.predict(new_hours)
print(f"\nNew predictions:")
print(f"16 hours study → Expected score: {new_predictions[0]:.1f}")
print(f"17 hours study → Expected score: {new_predictions[1]:.1f}")
print(f"18 hours study → Expected score: {new_predictions[2]:.1f}")

# Visualize the results
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 8))

# Plot 1: Data and regression line
plt.subplot(2, 2, 1)
plt.scatter(X, y, color='blue', s=100, label='Actual Data (Noisy)', alpha=0.7)
plt.plot(X, y_pred, color='red', linewidth=2, label='Linear Regression Line')

# Plot the centroid (mean point)
centroid_x = np.mean(X)
centroid_y = np.mean(y)
plt.scatter(centroid_x, centroid_y, color='green', s=200, marker='*', 
            label=f'Centroid ({centroid_x:.1f}, {centroid_y:.1f})')

plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.title('Linear Regression: Study Hours vs Exam Score (Noisy Data)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: New predictions
plt.subplot(2, 2, 2)
plt.scatter(X, y, color='blue', s=100, label='Training Data', alpha=0.7)
plt.plot(X, y_pred, color='red', linewidth=2, label='Regression Line')

# Plot new predictions
plt.scatter(new_hours, new_predictions, color='green', s=150, marker='s', 
            label='New Predictions', edgecolors='black', linewidth=2)

plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.title('Linear Regression with New Predictions')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Residuals
plt.subplot(2, 2, 3)
residuals = y - y_pred
plt.scatter(y_pred, residuals, color='purple', alpha=0.7)
plt.axhline(y=0, color='red', linestyle='--', alpha=0.7)
plt.xlabel('Predicted Scores')
plt.ylabel('Residuals (Actual - Predicted)')
plt.title('Residual Plot')
plt.grid(True, alpha=0.3)

# Plot 4: Data distribution
plt.subplot(2, 2, 4)
plt.hist(residuals, bins=8, color='lightblue', alpha=0.7, edgecolor='black')
plt.xlabel('Residual Values')
plt.ylabel('Frequency')
plt.title('Distribution of Residuals')
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

# Show model equation and interpretation
print("\nModel Equation:")
print(f"Score = {model.coef_[0]:.2f} × Hours + {model.intercept_:.2f}")
print()
print("Interpretation:")
print(f"- For each additional hour of study, score increases by {model.coef_[0]:.2f} points")
print(f"- A student who studies 0 hours would expect a score of {model.intercept_:.2f}")
print(f"- The model explains {model.score(X, y)*100:.1f}% of the variance in exam scores")
print()
print("Data Quality Notes:")
print("- This dataset includes realistic noise and outliers")
print("- Some students perform better/worse than expected")
print("- This makes the regression more challenging and realistic")
print("- The model still finds the best linear relationship despite the noise")
