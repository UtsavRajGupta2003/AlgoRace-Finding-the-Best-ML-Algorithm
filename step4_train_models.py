# ============================================================
#   STEP 4 : TRAIN ALL ML MODELS
#   Project : ML Algorithm Comparison
#   Author  : Utsav
#   Purpose : This file trains 7 different Machine Learning
#             algorithms on the training data and saves all
#             trained models for evaluation in Step 5
# ============================================================

# ── IMPORT LIBRARIES ─────────────────────────────────────────
# numpy → used to load the preprocessed .npy files from Step 3
import numpy as np

# pickle → used to save all trained models to a file
import pickle

# ── IMPORT ML ALGORITHMS ──────────────────────────────────────
# Each of these is a different ML algorithm from sklearn library

# LogisticRegression → finds a mathematical boundary between classes
# Despite the name, it is used for CLASSIFICATION not regression
from sklearn.linear_model import LogisticRegression

# DecisionTreeClassifier → creates a tree of yes/no questions to classify
from sklearn.tree import DecisionTreeClassifier

# RandomForestClassifier → creates many decision trees and combines their votes
# GradientBoostingClassifier → trains trees one by one, each fixing previous errors
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# SVC (Support Vector Classifier) → finds the best boundary/line between classes
from sklearn.svm import SVC

# KNeighborsClassifier → classifies by looking at K nearest data points
from sklearn.neighbors import KNeighborsClassifier

# GaussianNB (Naive Bayes) → uses probability theory to classify
from sklearn.naive_bayes import GaussianNB

# accuracy_score → calculates what % of predictions were correct
from sklearn.metrics import accuracy_score


# ── MAIN FUNCTION ─────────────────────────────────────────────
def train_models():
    """
    This function:
    1. Loads preprocessed training and testing data from Step 3
    2. Defines 7 different ML algorithms
    3. Trains each algorithm on the training data
    4. Shows training and testing accuracy for each model
    5. Saves all trained models to a file for Step 5
    """

    # ── LOAD PREPROCESSED DATA ────────────────────────────────
    # Load the scaled training and testing data saved in Step 3
    X_train = np.load('X_train.npy')  # Training features (120 rows, 4 columns)
    X_test  = np.load('X_test.npy')   # Testing features  (30 rows, 4 columns)
    y_train = np.load('y_train.npy')  # Training labels   (120 values: 0, 1, or 2)
    y_test  = np.load('y_test.npy')   # Testing labels    (30 values: 0, 1, or 2)

    print("=" * 50)
    print("   STEP 4 : TRAINING ALL ML MODELS")
    print("=" * 50)

    # ── DEFINE ALL 7 ML ALGORITHMS ────────────────────────────
    # Each model is stored in a dictionary with a name as key
    models = {

        # ALGORITHM 1: Logistic Regression
        # max_iter=200   → allow up to 200 iterations to find the best boundary
        # random_state=42 → for reproducibility (same result every run)
        "Logistic Regression": LogisticRegression(max_iter=200, random_state=42),

        # ALGORITHM 2: Decision Tree
        # Creates a tree of if/else conditions to classify data
        # random_state=42 → ensures same tree structure every run
        "Decision Tree": DecisionTreeClassifier(random_state=42),

        # ALGORITHM 3: Random Forest
        # n_estimators=100 → creates 100 decision trees
        # Each tree votes and the majority wins (ensemble method)
        # Usually more accurate than a single Decision Tree
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),

        # ALGORITHM 4: SVM (Support Vector Machine)
        # Finds the widest possible boundary (margin) between classes
        # probability=True → allows us to get probability scores (needed for AUC)
        # random_state=42  → for reproducibility
        "SVM": SVC(probability=True, random_state=42),

        # ALGORITHM 5: KNN (K-Nearest Neighbors)
        # n_neighbors=5 → looks at 5 closest data points and takes a majority vote
        # Simple but powerful algorithm — no training needed, just memorizes data
        "KNN": KNeighborsClassifier(n_neighbors=5),

        # ALGORITHM 6: Naive Bayes (Gaussian)
        # Uses Bayes theorem with probability to classify
        # Assumes features are independent of each other (naive assumption)
        # Fast and works well for small datasets
        "Naive Bayes": GaussianNB(),

        # ALGORITHM 7: Gradient Boosting
        # Trains trees one by one, where each new tree corrects errors of previous trees
        # n_estimators=100 → trains 100 trees sequentially
        # Usually one of the most accurate algorithms
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    # ── TRAIN AND EVALUATE EACH MODEL ─────────────────────────
    trained_models = {}  # Dictionary to store trained model objects

    print(f"\n{'Algorithm':<25} {'Status':>15} {'Train Acc':>12} {'Test Acc':>10}")
    print("-" * 65)

    for name, model in models.items():

        # TRAIN the model:
        # model.fit() → the model LEARNS patterns from training data
        # X_train → input features the model learns from
        # y_train → correct answers the model tries to learn
        model.fit(X_train, y_train)

        # PREDICT on training data to check training accuracy
        # High training accuracy = model learned well
        # If train accuracy is 100% but test is low → model is OVERFITTING
        train_acc = accuracy_score(y_train, model.predict(X_train))

        # PREDICT on testing data (data the model has NEVER seen)
        # This is the REAL measure of how good the model is
        test_acc = accuracy_score(y_test, model.predict(X_test))

        # Store the trained model in our dictionary
        trained_models[name] = model

        # Print accuracy results for this model
        print(f"{name:<25} {'✅ Trained':>15} {train_acc*100:>11.2f}% {test_acc*100:>9.2f}%")

    # ── SAVE ALL TRAINED MODELS ────────────────────────────────
    # Save all 7 trained models to a single file using pickle
    # This allows Step 5 to load and evaluate them without retraining
    with open('trained_models.pkl', 'wb') as f:
        pickle.dump(trained_models, f)

    print("\n✅ All 7 trained models saved as 'trained_models.pkl'")
    print("   Load them in Step 5 using pickle.load()")

    # Return trained models in case this function is called from main.py
    return trained_models


# ── RUN THE FUNCTION ──────────────────────────────────────────
# Only runs when this file is executed directly
if __name__ == "__main__":
    train_models()
