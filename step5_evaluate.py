# ============================================================
#   STEP 5 : EVALUATE ALL MODELS
#   Project : ML Algorithm Comparison
#   Author  : Utsav
#   Purpose : This file loads all trained models from Step 4
#             and evaluates them using multiple metrics to find
#             the best performing algorithm
# ============================================================

# ── IMPORT LIBRARIES ─────────────────────────────────────────
# numpy  → used to load .npy files
import numpy as np

# pickle → used to load the trained models saved in Step 4
import pickle

# pandas → used to create and save a results table as CSV
import pandas as pd

# ── IMPORT EVALUATION METRICS ─────────────────────────────────
# accuracy_score  → what % of predictions were correct
from sklearn.metrics import accuracy_score

# classification_report → detailed report with precision, recall, F1 per class
from sklearn.metrics import classification_report

# confusion_matrix → table showing correct vs incorrect predictions
from sklearn.metrics import confusion_matrix

# roc_auc_score → measures overall quality of model (1.0 = perfect, 0.5 = random)
from sklearn.metrics import roc_auc_score

# f1_score → harmonic mean of precision and recall
from sklearn.metrics import f1_score

# precision_score → of all predicted positives, how many were actually positive
from sklearn.metrics import precision_score

# recall_score → of all actual positives, how many did the model find
from sklearn.metrics import recall_score


# ── MAIN FUNCTION ─────────────────────────────────────────────
def evaluate_models():
    """
    This function:
    1. Loads testing data and all trained models
    2. Makes predictions for each model
    3. Calculates 5 evaluation metrics for each model
    4. Prints a comparison table
    5. Shows detailed report for the best model
    6. Saves all results to CSV and pickle files
    """

    # ── LOAD TEST DATA ────────────────────────────────────────
    # Load only the TEST data (models are evaluated on unseen data)
    X_test = np.load('X_test.npy')  # 30 test samples (scaled features)
    y_test = np.load('y_test.npy')  # 30 true labels (correct answers)

    # ── LOAD TRAINED MODELS ───────────────────────────────────
    # Load all 7 models saved by Step 4
    with open('trained_models.pkl', 'rb') as f:  # 'rb' = read in binary mode
        models = pickle.load(f)

    # Human-readable names for the 3 flower classes
    target_names = ['Setosa', 'Versicolor', 'Virginica']

    print("=" * 50)
    print("   STEP 5 : MODEL EVALUATION")
    print("=" * 50)

    # Dictionary to store all results for comparison
    results = {}

    # Print table header
    print(f"\n{'Algorithm':<25} {'Accuracy':>10} {'Precision':>11} {'Recall':>8} {'F1':>8} {'AUC':>8}")
    print("-" * 75)

    # ── EVALUATE EACH MODEL ───────────────────────────────────
    for name, model in models.items():

        # PREDICT class labels for test data
        # model.predict() returns 0, 1, or 2 for each test sample
        y_pred = model.predict(X_test)

        # PREDICT class probabilities for test data
        # model.predict_proba() returns probability for each class
        # Needed for calculating ROC-AUC score
        y_proba = model.predict_proba(X_test)

        # ── CALCULATE METRICS ─────────────────────────────────

        # ACCURACY → (correct predictions) / (total predictions)
        # Example: 28 correct out of 30 → accuracy = 93.33%
        acc = accuracy_score(y_test, y_pred)

        # PRECISION → when model predicts class X, how often is it right?
        # average='weighted' → accounts for class imbalance
        prec = precision_score(y_test, y_pred, average='weighted')

        # RECALL → of all actual class X samples, how many did model find?
        # Also called Sensitivity or True Positive Rate
        rec = recall_score(y_test, y_pred, average='weighted')

        # F1-SCORE → balance between precision and recall
        # Formula: F1 = 2 * (precision * recall) / (precision + recall)
        # Useful when you want to balance both precision and recall
        f1 = f1_score(y_test, y_pred, average='weighted')

        # ROC-AUC → measures model's ability to distinguish between classes
        # multi_class='ovr' → One vs Rest strategy for multi-class problems
        # 1.0 = perfect model, 0.5 = random guessing
        auc = roc_auc_score(y_test, y_proba, multi_class='ovr')

        # Store all results for this model
        results[name] = {
            'Accuracy' : acc,
            'Precision': prec,
            'Recall'   : rec,
            'F1-Score' : f1,
            'ROC-AUC'  : auc,
            'y_pred'   : y_pred  # Store predictions for confusion matrix in Step 6
        }

        # Print metrics for this model
        print(f"{name:<25} {acc*100:>9.2f}% {prec*100:>10.2f}% {rec*100:>7.2f}% {f1*100:>7.2f}% {auc:>8.4f}")

    # ── FIND BEST MODEL ───────────────────────────────────────
    # Find the model with the highest accuracy score
    best = max(results, key=lambda x: results[x]['Accuracy'])
    print(f"\n🏆 Best Model : {best} ({results[best]['Accuracy']*100:.2f}% accuracy)")

    # ── DETAILED CLASSIFICATION REPORT ───────────────────────
    # Print a detailed report for the best model
    # Shows Precision, Recall, F1 for each flower class separately
    print(f"\n📋 Detailed Classification Report for {best}:")
    print(classification_report(
        y_test,
        results[best]['y_pred'],
        target_names=target_names
    ))
    # How to read this report:
    # precision → when model says "Setosa", how often is it right?
    # recall    → of all actual Setosas, how many did model find?
    # f1-score  → balance of precision and recall
    # support   → how many samples of each class in test set

    # ── SAVE RESULTS TO CSV ───────────────────────────────────
    # Create a clean DataFrame of results (excluding y_pred column)
    df_results = pd.DataFrame({
        k: {m: round(v, 4) for m, v in vals.items() if m != 'y_pred'}
        for k, vals in results.items()
    }).T  # .T transposes so models are rows and metrics are columns

    # Save to CSV so it can be opened in Excel for reporting
    df_results.to_csv('model_results.csv')
    print("✅ Results table saved as 'model_results.csv'")

    # ── SAVE RESULTS FOR VISUALIZATION ───────────────────────
    # Save the full results dictionary (with y_pred) for Step 6
    # Step 6 needs y_pred to create confusion matrices
    with open('eval_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("✅ Full evaluation results saved as 'eval_results.pkl'")

    return results


# ── RUN THE FUNCTION ──────────────────────────────────────────
# Only runs when this file is executed directly
if __name__ == "__main__":
    evaluate_models()
