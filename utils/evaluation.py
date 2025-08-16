"""
Evaluation Utilities
===================

This module provides utility functions for evaluating the performance
of machine learning models using various metrics.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)


def evaluate_regression(y_true, y_pred, model_name="Model"):
    """
    Evaluate regression model performance.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True target values
    y_pred : np.ndarray
        Predicted target values
    model_name : str
        Name of the model for display
        
    Returns:
    --------
    dict : Dictionary containing evaluation metrics
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n{model_name} - Regression Performance:")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    }


def evaluate_classification(y_true, y_pred, y_prob=None, model_name="Model"):
    """
    Evaluate classification model performance.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True target labels
    y_pred : np.ndarray
        Predicted target labels
    y_prob : np.ndarray, optional
        Predicted probabilities for ROC curve
    model_name : str
        Name of the model for display
        
    Returns:
    --------
    dict : Dictionary containing evaluation metrics
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    print(f"\n{model_name} - Classification Performance:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Print detailed classification report
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_true, y_pred))
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }
    
    # Plot confusion matrix
    plot_confusion_matrix(y_true, y_pred, model_name)
    
    # Plot ROC curve if probabilities are provided
    if y_prob is not None:
        plot_roc_curve(y_true, y_prob, model_name)
    
    return metrics


def plot_confusion_matrix(y_true, y_pred, model_name="Model"):
    """
    Plot confusion matrix for classification results.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True target labels
    y_pred : np.ndarray
        Predicted target labels
    model_name : str
        Name of the model for display
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=np.unique(y_true),
                yticklabels=np.unique(y_true))
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.show()


def plot_roc_curve(y_true, y_prob, model_name="Model"):
    """
    Plot ROC curve for binary classification.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True target labels (binary)
    y_prob : np.ndarray
        Predicted probabilities
    model_name : str
        Name of the model for display
    """
    # Handle multi-class case by using one-vs-rest
    if len(np.unique(y_true)) > 2:
        print("ROC curve for multi-class classification not implemented yet.")
        return
    
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_learning_curve(train_sizes, train_scores, val_scores, model_name="Model"):
    """
    Plot learning curve showing training and validation scores.
    
    Parameters:
    -----------
    train_sizes : np.ndarray
        Training set sizes
    train_scores : np.ndarray
        Training scores for each training set size
    val_scores : np.ndarray
        Validation scores for each training set size
    model_name : str
        Name of the model for display
    """
    plt.figure(figsize=(10, 6))
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    plt.plot(train_sizes, train_mean, 'o-', color='r', label='Training score')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                     alpha=0.1, color='r')
    
    plt.plot(train_sizes, val_mean, 'o-', color='g', label='Cross-validation score')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                     alpha=0.1, color='g')
    
    plt.xlabel('Training Examples')
    plt.ylabel('Score')
    plt.title(f'Learning Curve - {model_name}')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def compare_models(model_results, metric='accuracy'):
    """
    Compare multiple models based on a specific metric.
    
    Parameters:
    -----------
    model_results : dict
        Dictionary with model names as keys and metric dictionaries as values
    metric : str
        Metric to compare (default: 'accuracy')
    """
    model_names = list(model_results.keys())
    metric_values = [model_results[name][metric] for name in model_names]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_names, metric_values, color='skyblue', alpha=0.7)
    
    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.4f}', ha='center', va='bottom')
    
    plt.xlabel('Models')
    plt.ylabel(metric.capitalize())
    plt.title(f'Model Comparison - {metric.capitalize()}')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.show()
    
    # Print comparison table
    print(f"\nModel Comparison - {metric.capitalize()}:")
    print("-" * 40)
    for name, value in zip(model_names, metric_values):
        print(f"{name:20s}: {value:.4f}")
