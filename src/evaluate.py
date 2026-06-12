# src/evaluate.py
# Generates all evaluation plots and saves to output_images/

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from sklearn.metrics import confusion_matrix, classification_report

os.makedirs('output_images', exist_ok=True)

CLASS_NAMES = ['acc', 'good', 'unacc', 'vgood']

def plot_model_comparison(results):
    """Bar chart of accuracy across all models"""
    names      = list(results.keys())
    accuracies = [results[n]['accuracy'] for n in names]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(names, accuracies,
                   color=['#4C72B0','#DD8452','#55A868','#C44E52','#8172B2'])
    plt.ylim(0, 110)
    plt.ylabel('Accuracy (%)')
    plt.title('Model Comparison — Accuracy')

    # Add value labels on top of bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1,
                 f'{acc}%', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig('output_images/model_comparison.png', dpi=150)
    plt.close()
    print("Saved: model_comparison.png")

def plot_confusion_matrix(y_test, y_pred, model_name):
    """Heatmap confusion matrix for best model"""
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES)
    plt.title(f'Confusion Matrix — {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('output_images/confusion_matrix.png', dpi=150)
    plt.close()
    print("Saved: confusion_matrix.png")

def plot_feature_importance(model, feature_names, model_name):
    """Feature importance for tree-based models"""
    if not hasattr(model, 'feature_importances_'):
        print(f"Skipping feature importance for {model_name}")
        return

    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1]

    plt.figure(figsize=(8, 5))
    plt.bar(range(len(indices)),
            importances[indices], color='steelblue')
    plt.xticks(range(len(indices)),
               [feature_names[i] for i in indices], rotation=30)
    plt.title(f'Feature Importances — {model_name}')
    plt.tight_layout()
    plt.savefig('output_images/feature_importance.png', dpi=150)
    plt.close()
    print("Saved: feature_importance.png")

def plot_class_distribution(y_test, y_pred, model_name):
    """Compare actual vs predicted class counts"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(CLASS_NAMES,
                [list(y_test).count(i) for i in range(4)],
                color='steelblue')
    axes[0].set_title('Actual Class Distribution')
    axes[0].set_ylabel('Count')

    axes[1].bar(CLASS_NAMES,
                [list(y_pred).count(i) for i in range(4)],
                color='coral')
    axes[1].set_title(f'Predicted Class Distribution — {model_name}')
    axes[1].set_ylabel('Count')

    plt.tight_layout()
    plt.savefig('output_images/class_distribution.png', dpi=150)
    plt.close()
    print("Saved: class_distribution.png")

def print_classification_report(y_test, y_pred, model_name):
    print(f"\n--- Classification Report: {model_name} ---")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))