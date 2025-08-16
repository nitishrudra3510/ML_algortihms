"""
Data Generator Utilities
=======================

This module provides utility functions for generating synthetic datasets
to test and demonstrate various machine learning algorithms.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification, make_regression, make_blobs
from sklearn.model_selection import train_test_split


def generate_linear_regression_data(n_samples=100, noise=0.1, random_state=42):
    """
    Generate synthetic data for linear regression.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    noise : float
        Standard deviation of Gaussian noise
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target values
    """
    np.random.seed(random_state)
    X = np.random.randn(n_samples, 1) * 10
    y = 2 * X.flatten() + 1 + np.random.normal(0, noise, n_samples)
    return X, y


def generate_logistic_regression_data(n_samples=200, n_features=2, n_classes=2, 
                                    n_clusters_per_class=1, random_state=42):
    """
    Generate synthetic data for logistic regression.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    n_features : int
        Number of features
    n_classes : int
        Number of classes
    n_clusters_per_class : int
        Number of clusters per class
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target labels
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_classes=n_classes,
        n_clusters_per_class=n_clusters_per_class,
        n_redundant=0,
        n_informative=n_features,
        random_state=random_state
    )
    return X, y


def generate_clustering_data(n_samples=300, n_features=2, n_clusters=3, 
                           cluster_std=1.0, random_state=42):
    """
    Generate synthetic data for clustering algorithms.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    n_features : int
        Number of features
    n_clusters : int
        Number of clusters
    cluster_std : float
        Standard deviation of clusters
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Cluster labels
    """
    X, y = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_clusters,
        cluster_std=cluster_std,
        random_state=random_state
    )
    return X, y


def generate_regression_data(n_samples=100, n_features=1, noise=0.1, 
                           random_state=42):
    """
    Generate synthetic data for regression problems.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    n_features : int
        Number of features
    noise : float
        Standard deviation of Gaussian noise
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target values
    """
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        noise=noise,
        random_state=random_state
    )
    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets.
    
    Parameters:
    -----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target values/labels
    test_size : float
        Proportion of data to use for testing
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    X_train, X_test, y_train, y_test : tuple
        Training and testing data splits
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def plot_data(X, y, title="Data Visualization", xlabel="Feature 1", ylabel="Feature 2"):
    """
    Plot 2D data with different colors for different classes.
    
    Parameters:
    -----------
    X : np.ndarray
        Feature matrix (2D)
    y : np.ndarray
        Target labels
    title : str
        Plot title
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    """
    plt.figure(figsize=(10, 6))
    
    if len(X.shape) == 1:
        # 1D data
        plt.scatter(X, y, alpha=0.7)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
    else:
        # 2D data
        unique_labels = np.unique(y)
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = y == label
            plt.scatter(X[mask, 0], X[mask, 1], c=[colors[i]], 
                       label=f'Class {label}', alpha=0.7)
        
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.legend()
    
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_decision_boundary(X, y, model, title="Decision Boundary", 
                          xlabel="Feature 1", ylabel="Feature 2"):
    """
    Plot decision boundary for 2D classification problems.
    
    Parameters:
    -----------
    X : np.ndarray
        Feature matrix (2D)
    y : np.ndarray
        Target labels
    model : object
        Trained model with predict method
    title : str
        Plot title
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    """
    plt.figure(figsize=(10, 6))
    
    # Create mesh grid
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    
    # Make predictions on mesh grid
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plot decision boundary
    plt.contourf(xx, yy, Z, alpha=0.4)
    
    # Plot data points
    unique_labels = np.unique(y)
    colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = y == label
        plt.scatter(X[mask, 0], X[mask, 1], c=[colors[i]], 
                   label=f'Class {label}', alpha=0.7)
    
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
