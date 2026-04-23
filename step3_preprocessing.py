# ============================================================
#   STEP 3 : DATA PREPROCESSING
#   Project : ML Algorithm Comparison
#   Author  : Utsav
#   Purpose : This file prepares the raw data for ML algorithms
#             by cleaning it, splitting it into train/test sets,
#             and scaling the features to the same range
# ============================================================

# ── IMPORT LIBRARIES ─────────────────────────────────────────
# pandas → used to read the CSV file saved in Step 1
import pandas as pd

# numpy → used for saving arrays as .npy files
import numpy as np

# train_test_split → splits data into training and testing sets
from sklearn.model_selection import train_test_split

# StandardScaler → scales all features to have mean=0 and std=1
# This ensures no single feature dominates others due to large values
from sklearn.preprocessing import StandardScaler

# pickle → used to save Python objects (like the scaler) to a file
import pickle


# ── MAIN FUNCTION ─────────────────────────────────────────────
def preprocess_data():
    """
    This function preprocesses the data:
    1. Loads the dataset from CSV
    2. Separates features (X) and labels (y)
    3. Checks for missing values
    4. Splits data into training (80%) and testing (20%) sets
    5. Scales features using StandardScaler
    6. Saves all preprocessed data for use in later steps
    """

    # ── LOAD DATA ─────────────────────────────────────────────
    # Read the CSV file saved in Step 1
    df = pd.read_csv('iris_dataset.csv')

    # Define the 4 feature column names (input variables for ML)
    features = [
        'sepal length (cm)',
        'sepal width (cm)',
        'petal length (cm)',
        'petal width (cm)'
    ]

    print("=" * 50)
    print("   STEP 3 : DATA PREPROCESSING")
    print("=" * 50)

    # ── SEPARATE FEATURES AND LABELS ──────────────────────────
    # X → input features (the 4 measurements)
    #     This is what the ML model uses to LEARN and PREDICT
    X = df[features]

    # y → target label (0=Setosa, 1=Versicolor, 2=Virginica)
    #     This is what the ML model is trying to PREDICT
    y = df['target']

    # ── CHECK FOR MISSING VALUES ───────────────────────────────
    # Missing values (NaN) can cause errors in ML algorithms
    # If found, we would need to fill or remove them
    print(f"\n🔍 Missing Values per Column:")
    print(X.isnull().sum())
    # Expected output: 0 for all columns (Iris is a clean dataset)

    # ── TRAIN-TEST SPLIT ──────────────────────────────────────
    # We split the 150 rows into:
    #   - Training set (80% = 120 rows) → ML model LEARNS from this
    #   - Testing set  (20% = 30 rows)  → ML model is TESTED on this
    # 
    # test_size=0.2   → 20% data goes to testing
    # random_state=42 → ensures same split every time we run (reproducibility)
    # stratify=y      → ensures equal proportion of each flower type in both sets
    #                   (without this, one set might have too many of one type)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"\n📊 Train size : {X_train.shape[0]} samples (80%)")
    print(f"📊 Test  size : {X_test.shape[0]} samples (20%)")

    # ── FEATURE SCALING (STANDARDIZATION) ────────────────────
    # ML algorithms like SVM and KNN are sensitive to feature scales
    # Example: if one feature is in range 0-10 and another in 100-1000,
    #          the larger one will dominate and give wrong results
    #
    # StandardScaler transforms each feature so that:
    #   - Mean  = 0  (average value becomes 0)
    #   - Std   = 1  (standard deviation becomes 1)
    #
    # Formula: scaled_value = (original_value - mean) / std_deviation
    scaler = StandardScaler()

    # fit_transform on TRAINING data:
    # fit()       → calculates mean and std from training data
    # transform() → applies scaling to training data
    X_train_scaled = scaler.fit_transform(X_train)

    # transform() ONLY on TEST data:
    # We use the SAME mean and std from training data
    # We do NOT fit again — that would cause data leakage!
    X_test_scaled = scaler.transform(X_test)

    print(f"\n📏 Scaling Done (StandardScaler)")
    print(f"   Mean (before scaling) : {scaler.mean_.round(3)}")
    print(f"   Std  (before scaling) : {scaler.scale_.round(3)}")

    # ── SAVE PREPROCESSED DATA ────────────────────────────────
    # Save as .npy (NumPy binary) files for fast loading in later steps

    # Save training features (scaled)
    np.save('X_train.npy', X_train_scaled)

    # Save testing features (scaled)
    np.save('X_test.npy', X_test_scaled)

    # Save training labels (0, 1, 2)
    np.save('y_train.npy', y_train.values)

    # Save testing labels (0, 1, 2)
    np.save('y_test.npy', y_test.values)

    # Save the fitted scaler using pickle
    # We save this so we can use it later to scale new/unseen data
    # before making predictions with our trained model
    with open('scaler.pkl', 'wb') as f:  # 'wb' = write in binary mode
        pickle.dump(scaler, f)

    print("\n✅ Preprocessed data saved:")
    print("   X_train.npy  → Training features (scaled)")
    print("   X_test.npy   → Testing features (scaled)")
    print("   y_train.npy  → Training labels")
    print("   y_test.npy   → Testing labels")
    print("   scaler.pkl   → Fitted StandardScaler object")


# ── RUN THE FUNCTION ──────────────────────────────────────────
# Only runs when this file is executed directly
if __name__ == "__main__":
    preprocess_data()
