# ============================================================
#   STEP 6 : VISUALIZATIONS
#   Project : ML Algorithm Comparison
#   Author  : Utsav
#   Purpose : This file creates visual charts and graphs to
#             compare the performance of all 7 ML algorithms
#             making the results easy to understand at a glance
# ============================================================

# ── IMPORT LIBRARIES ─────────────────────────────────────────
# numpy  → used to load .npy files and create arrays
import numpy as np

# pickle → used to load evaluation results from Step 5
import pickle

# matplotlib → used to create bar charts and subplots
import matplotlib.pyplot as plt

# seaborn → used to create beautiful heatmaps (confusion matrices)
import seaborn as sns

# confusion_matrix → creates a table of correct vs wrong predictions
from sklearn.metrics import confusion_matrix

import warnings
warnings.filterwarnings('ignore')  # Suppress unnecessary warnings


# ── MAIN FUNCTION ─────────────────────────────────────────────
def visualize_results():
    """
    This function creates 4 types of visualization charts:
    1. Accuracy Comparison Bar Chart
    2. Multi-Metric Comparison Chart (Accuracy + F1 + AUC)
    3. Confusion Matrices for all 7 models
    4. ROC-AUC Score Comparison Chart
    All charts are saved as PNG image files
    """

    # ── LOAD DATA ─────────────────────────────────────────────
    # Load test labels (correct answers) for confusion matrix
    X_test = np.load('X_test.npy')
    y_test = np.load('y_test.npy')

    # Load evaluation results saved by Step 5
    # Contains: Accuracy, Precision, Recall, F1, AUC, y_pred for each model
    with open('eval_results.pkl', 'rb') as f:
        results = pickle.load(f)

    # Human-readable flower class names for axis labels
    target_names = ['Setosa', 'Versicolor', 'Virginica']

    # Extract model names and metric scores into separate lists
    model_names = list(results.keys())                              # List of algorithm names
    accuracies  = [results[n]['Accuracy']  * 100 for n in model_names]  # Convert to %
    f1_scores   = [results[n]['F1-Score']  * 100 for n in model_names]  # Convert to %
    aucs        = [results[n]['ROC-AUC']         for n in model_names]  # Already 0-1 scale

    # Find the best model by highest accuracy (used for color highlighting)
    best_model = max(results, key=lambda x: results[x]['Accuracy'])

    print("=" * 50)
    print("   STEP 6 : GENERATING VISUALIZATIONS")
    print("=" * 50)

    # ── PLOT 1: ACCURACY COMPARISON BAR CHART ─────────────────
    # A simple bar chart comparing the accuracy of all 7 models
    # Best model is highlighted in RED, others in TEAL
    plt.figure(figsize=(12, 5))

    # Color each bar — red for best model, teal for others
    colors = ['#FF6B6B' if n == best_model else '#4ECDC4' for n in model_names]

    # Create the bar chart
    bars = plt.bar(
        model_names,      # X-axis → model names
        accuracies,       # Y-axis → accuracy percentages
        color=colors,     # Bar colors
        edgecolor='black', # Black border around each bar
        linewidth=0.7      # Thickness of the border
    )

    plt.title('Accuracy Comparison of All Models', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy (%)')
    plt.ylim([80, 105])  # Start Y-axis at 80% to better show differences
    plt.xticks(rotation=30, ha='right')  # Rotate model names for readability

    # Add accuracy percentage label on top of each bar
    for bar, acc in zip(bars, accuracies):
        plt.text(
            bar.get_x() + bar.get_width() / 2,  # X position: center of bar
            bar.get_height() + 0.3,              # Y position: just above bar
            f'{acc:.1f}%',                       # Text: accuracy with 1 decimal
            ha='center', va='bottom', fontsize=9
        )

    plt.tight_layout()
    plt.savefig('viz_accuracy.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n✅ Accuracy chart saved as 'viz_accuracy.png'")

    # ── PLOT 2: MULTI-METRIC COMPARISON CHART ─────────────────
    # A grouped bar chart showing 3 metrics side by side for each model
    # This gives a complete picture of each model's performance
    x = np.arange(len(model_names))  # Position of each group on X-axis
    width = 0.25                      # Width of each individual bar

    fig, ax = plt.subplots(figsize=(14, 6))

    # Draw 3 groups of bars for each model:
    # Group 1: Accuracy (red bars) — shifted left by 'width'
    ax.bar(x - width, accuracies, width, label='Accuracy', color='#FF6B6B', edgecolor='black')

    # Group 2: F1-Score (teal bars) — in the center
    ax.bar(x, f1_scores, width, label='F1-Score', color='#4ECDC4', edgecolor='black')

    # Group 3: ROC-AUC (blue bars) — shifted right by 'width'
    # Multiply AUC by 100 to show on same scale as accuracy and F1
    ax.bar(x + width, [a * 100 for a in aucs], width, label='ROC-AUC (×100)', color='#45B7D1', edgecolor='black')

    ax.set_title('Multi-Metric Model Comparison', fontsize=14, fontweight='bold')
    ax.set_ylabel('Score (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=30, ha='right')
    ax.set_ylim([80, 110])
    ax.legend()  # Show legend explaining each color

    plt.tight_layout()
    plt.savefig('viz_multi_metric.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Multi-metric chart saved as 'viz_multi_metric.png'")

    # ── PLOT 3: CONFUSION MATRICES ────────────────────────────
    # A confusion matrix shows:
    # - Rows    → Actual (true) flower types
    # - Columns → Predicted flower types
    # - Numbers → How many flowers were classified into each category
    #
    # Perfect model: all numbers on the DIAGONAL, zeros everywhere else
    # Example:
    #          Setosa  Versicolor  Virginica
    # Setosa  [  10         0          0  ]  → all 10 Setosas correctly identified
    # Versi   [   0        10          0  ]  → all 10 Versicolors correctly identified
    # Virgin  [   0         0         10  ]  → all 10 Virginicas correctly identified

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))  # 2 rows, 4 columns of subplots
    fig.suptitle('Confusion Matrices - All Algorithms', fontsize=16, fontweight='bold')

    # Create one confusion matrix for each model
    for ax, (name, res) in zip(axes.flatten(), results.items()):

        # Calculate the confusion matrix
        # y_test   → actual correct labels
        # y_pred   → what the model predicted
        cm = confusion_matrix(y_test, res['y_pred'])

        # Draw the confusion matrix as a colored heatmap
        sns.heatmap(
            cm,
            annot=True,              # Show numbers inside each cell
            fmt='d',                 # Format as integer (not decimal)
            cmap='Blues',            # Color scheme: darker = higher number
            ax=ax,                   # Which subplot to draw on
            xticklabels=target_names, # Column labels (predicted)
            yticklabels=target_names  # Row labels (actual)
        )

        # Title shows model name and its accuracy
        ax.set_title(f"{name}\nAcc: {res['Accuracy']*100:.1f}%", fontsize=10)
        ax.set_xlabel('Predicted')  # X-axis label
        ax.set_ylabel('Actual')     # Y-axis label

    # Hide the last subplot (we have 7 models but 8 subplots)
    axes.flatten()[-1].set_visible(False)

    plt.tight_layout()
    plt.savefig('viz_confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Confusion matrices saved as 'viz_confusion_matrices.png'")

    # ── PLOT 4: ROC-AUC SCORE COMPARISON ─────────────────────
    # ROC-AUC measures how well a model distinguishes between classes
    # Score of 1.0 = perfect model
    # Score of 0.5 = random guessing (coin flip)
    # Higher is better!
    plt.figure(figsize=(10, 5))

    bars = plt.bar(
        model_names,
        aucs,             # AUC scores (0 to 1 scale)
        color='#96CEB4',  # Green color for all bars
        edgecolor='black',
        linewidth=0.7
    )

    plt.title('ROC-AUC Score Comparison', fontsize=14, fontweight='bold')
    plt.ylabel('ROC-AUC Score')
    plt.ylim([0.95, 1.01])  # Start near 0.95 to better show small differences
    plt.xticks(rotation=30, ha='right')

    # Add AUC score label on top of each bar
    for bar, auc in zip(bars, aucs):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.001,
            f'{auc:.4f}',  # Show 4 decimal places for precision
            ha='center', va='bottom', fontsize=9
        )

    plt.tight_layout()
    plt.savefig('viz_roc_auc.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ ROC-AUC chart saved as 'viz_roc_auc.png'")

    print("\n✅ All 4 Visualizations Complete!")


# ── RUN THE FUNCTION ──────────────────────────────────────────
# Only runs when this file is executed directly
if __name__ == "__main__":
    visualize_results()
