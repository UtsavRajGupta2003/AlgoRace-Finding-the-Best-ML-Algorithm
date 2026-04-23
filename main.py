# ============================================================
#   MAIN : RUN COMPLETE ML PROJECT
#   Project : ML Algorithm Comparison
#   Author  : Utsav
#   Purpose : This is the MASTER file that runs all 7 steps
#             of the ML project in the correct order
#             Just run: python main.py
# ============================================================

# ── IMPORT SYSTEM LIBRARIES ───────────────────────────────────
# os  → used to get the current directory path
import os

# sys → used to add the project folder to Python's search path
#       so it can find and import all step files
import sys

# Add the folder where this file is located to Python's path
# This ensures all step files can be imported correctly
# regardless of where you run this file from
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# ── IMPORT ALL STEP FUNCTIONS ─────────────────────────────────
# Import the main function from each step file
# Each step file contains one function that performs that step

# Step 1: Loads the Iris dataset and saves it as CSV
from step1_load_data import load_data

# Step 2: Creates EDA visualizations (histograms, heatmap etc.)
from step2_eda import perform_eda

# Step 3: Preprocesses data (scaling, train/test split)
from step3_preprocessing import preprocess_data

# Step 4: Trains all 7 ML algorithms on training data
from step4_train_models import train_models

# Step 5: Evaluates all models and compares their performance
from step5_evaluate import evaluate_models

# Step 6: Creates visualization charts for model comparison
from step6_visualize import visualize_results

# Step 7: Prints final ranked summary of all models
from step7_summary import final_summary


# ── MAIN EXECUTION BLOCK ──────────────────────────────────────
# This block runs only when this file is executed directly
# Command to run: python main.py
if __name__ == "__main__":

    print("\n" + "=" * 55)
    print("   🚀 STARTING COMPLETE ML PROJECT by Utsav")
    print("=" * 55)

    # ── STEP 1: LOAD DATA ─────────────────────────────────────
    # Loads Iris dataset and saves as iris_dataset.csv
    print("\n📂 STEP 1: Loading Data...")
    load_data()

    # ── STEP 2: EDA ───────────────────────────────────────────
    # Creates 4 visualization plots and saves as PNG files
    print("\n📊 STEP 2: Performing EDA...")
    perform_eda()

    # ── STEP 3: PREPROCESSING ─────────────────────────────────
    # Scales features and splits into train/test sets
    # Saves preprocessed arrays as .npy files
    print("\n⚙️  STEP 3: Preprocessing Data...")
    preprocess_data()

    # ── STEP 4: TRAIN MODELS ──────────────────────────────────
    # Trains all 7 ML algorithms on training data
    # Saves all trained models as trained_models.pkl
    print("\n🤖 STEP 4: Training All Models...")
    train_models()

    # ── STEP 5: EVALUATE MODELS ───────────────────────────────
    # Tests all models on unseen test data
    # Calculates Accuracy, F1, AUC, Precision, Recall
    # Saves results as model_results.csv and eval_results.pkl
    print("\n📈 STEP 5: Evaluating All Models...")
    evaluate_models()

    # ── STEP 6: VISUALIZE RESULTS ─────────────────────────────
    # Creates 4 charts:
    # 1. Accuracy bar chart
    # 2. Multi-metric comparison chart
    # 3. Confusion matrices for all models
    # 4. ROC-AUC comparison chart
    print("\n🎨 STEP 6: Creating Visualizations...")
    visualize_results()

    # ── STEP 7: FINAL SUMMARY ─────────────────────────────────
    # Prints ranked leaderboard of all models
    # Shows best model with all its metrics
    print("\n📋 STEP 7: Printing Final Summary...")
    final_summary()

    # ── PROJECT COMPLETE ──────────────────────────────────────
    print("\n" + "=" * 55)
    print("   🎉 ALL DONE! Project completed successfully!")
    print("   📁 Check your folder for all output files.")
    print("=" * 55 + "\n")
