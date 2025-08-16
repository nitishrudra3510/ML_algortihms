"""
Support Vector Machines (SVM) Algorithm
======================================

This module implements Support Vector Machines in two ways:
1. From scratch using NumPy (Simplified SMO algorithm)
2. Using scikit-learn

Support Vector Machines are powerful supervised learning algorithms used for
classification, regression, and outlier detection. They work by finding the
optimal hyperplane that best separates different classes in the feature space.

Mathematical Foundation:
-----------------------
SVM aims to find the optimal hyperplane that maximizes the margin between classes.

For linearly separable data:
- Hyperplane equation: w^T x + b = 0
- Margin: 2 / ||w||
- Objective: minimize ||w||²/2 subject to y_i(w^T x_i + b) ≥ 1

The dual formulation leads to the Lagrangian:
L(α) = Σα_i - (1/2) Σα_i α_j y_i y_j x_i^T x_j

Where α_i are Lagrange multipliers and the decision function becomes:
f(x) = Σα_i y_i K(x_i, x) + b

Kernel Trick:
- Linear: K(x_i, x_j) = x_i^T x_j
- Polynomial: K(x_i, x_j) = (γ x_i^T x_j + r)^d
- RBF: K(x_i, x_j) = exp(-γ ||x_i - x_j||²)

Real-world Applications:
-----------------------
- Text and hypertext categorization
- Image classification
- Bioinformatics (protein classification)
- Face detection in images
- Handwriting recognition
- Medical diagnosis
- Financial forecasting
- Bioinformatics
"""



# 6. Support Vector Machine (SVM) → Finds best boundary
from sklearn.svm import SVC
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
model = SVC(kernel="linear").fit(X, y)

print("Prediction for first sample:", model.predict([X[0]]))

