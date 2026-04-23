# ============================================================
#   STEP 1 : LOAD DATASET
#   Project : ML Algorithm Comparison
#   Author  : Utsav
#   Purpose : This file loads the Iris dataset and saves it
#             as a CSV file for use in later steps
# ============================================================

# ── IMPORT LIBRARIES ─────────────────────────────────────────
# numpy  → used for numerical operations and array handling
import numpy as np

# pandas → used to create and work with DataFrames (like Excel tables)
import pandas as pd

# load_iris → built-in Iris dataset inside sklearn library
# No need to download — it comes pre-installed with sklearn!
from sklearn.datasets import load_iris


# ── MAIN FUNCTION ─────────────────────────────────────────────
def load_data():
    """
    This function:
    1. Loads the Iris dataset from sklearn
    2. Converts it into a pandas DataFrame
    3. Adds human-readable flower names
    4. Prints dataset information
    5. Saves dataset as a CSV file
    """

    # Load the Iris dataset from sklearn
    # iris.data   → contains the 4 feature columns (measurements)
    # iris.target → contains the labels (0, 1, 2 for 3 flower types)
    iris = load_iris()

    # Convert the raw dataset into a pandas DataFrame
    # This makes it easy to work with — like an Excel table
    # iris.feature_names gives us column names: sepal length, width, petal length, width
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)

    # Add the target column (0, 1, 2) which tells us what type of flower it is
    df['target'] = iris.target

    # Add a human-readable flower name column
    # 0 → Setosa, 1 → Versicolor, 2 → Virginica
    df['flower'] = df['target'].map({
        0: 'Setosa',
        1: 'Versicolor',
        2: 'Virginica'
    })

    # ── PRINT DATASET INFORMATION ─────────────────────────────
    print("=" * 50)
    print("   STEP 1 : DATASET LOADED SUCCESSFULLY")
    print("=" * 50)

    # Shape tells us (rows, columns) of the dataset
    print(f"\n📊 Shape     : {df.shape}")

    # Show all column names
    print(f"📋 Columns   : {list(df.columns)}")

    # Show how many flowers of each type are present
    # We expect 50 of each type → balanced dataset
    print(f"\n🌸 Class Distribution:\n{df['flower'].value_counts()}")

    # Show first 5 rows of the dataset to get a quick look at the data
    print(f"\n📈 First 5 Rows:\n{df.head()}")

    # Show statistical summary: mean, min, max, std etc.
    # This helps us understand the range and spread of each feature
    print(f"\n📉 Statistics:\n{df.describe()}")

    # ── SAVE DATASET AS CSV ───────────────────────────────────
    # Save the dataset to a CSV file so other steps can use it
    # index=False → don't save the row numbers as a column
    df.to_csv('iris_dataset.csv', index=False)
    print("\n✅ Dataset saved as 'iris_dataset.csv'")

    # Return both the DataFrame and the original iris object
    # Other functions may need the iris object for feature names etc.
    return df, iris


# ── RUN THE FUNCTION ──────────────────────────────────────────
# This block runs only when this file is executed directly
# If another file imports this, it will NOT run automatically
if __name__ == "__main__":
    df, iris = load_data()
