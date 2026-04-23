# ============================================================
#   STEP 2 : EXPLORATORY DATA ANALYSIS (EDA)
#   Project : ML Algorithm Comparison
#   Author  : Utsav
#   Purpose : This file visually explores the dataset using
#             graphs and charts to understand patterns in data
#             before applying Machine Learning algorithms
# ============================================================

# ── IMPORT LIBRARIES ─────────────────────────────────────────
# pandas → used to read the CSV file saved in Step 1
import pandas as pd

# matplotlib → used to create graphs and charts
import matplotlib.pyplot as plt

# seaborn → built on top of matplotlib, creates beautiful statistical graphs
import seaborn as sns

# warnings → used to suppress unnecessary warning messages
import warnings
warnings.filterwarnings('ignore')  # Hide warnings to keep output clean


# ── MAIN FUNCTION ─────────────────────────────────────────────
def perform_eda():
    """
    This function performs Exploratory Data Analysis (EDA):
    1. Reads the dataset saved by Step 1
    2. Creates histogram/distribution plots
    3. Creates boxplots
    4. Creates a correlation heatmap
    5. Creates a pairplot
    6. Saves all plots as PNG image files
    """

    # ── LOAD DATA ─────────────────────────────────────────────
    # Read the CSV file saved in Step 1
    df = pd.read_csv('iris_dataset.csv')

    # List of the 4 feature column names we will use for plotting
    features = [
        'sepal length (cm)',  # Length of the outer leaf of the flower
        'sepal width (cm)',   # Width of the outer leaf of the flower
        'petal length (cm)',  # Length of the inner colorful petal
        'petal width (cm)'    # Width of the inner colorful petal
    ]

    print("=" * 50)
    print("   STEP 2 : EXPLORATORY DATA ANALYSIS")
    print("=" * 50)

    # ── PLOT 1: FEATURE DISTRIBUTIONS (HISTOGRAM) ─────────────
    # A histogram shows how the values of a feature are spread out
    # We create 4 subplots — one for each feature
    # Each subplot shows 3 overlapping histograms (one per flower type)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))  # 2 rows, 2 columns of plots
    fig.suptitle('Feature Distributions by Flower Type', fontsize=16, fontweight='bold')

    # Loop through each feature and create its histogram
    for ax, feature in zip(axes.flatten(), features):
        # Group the data by flower type and plot each group separately
        for flower, grp in df.groupby('flower'):
            ax.hist(grp[feature], alpha=0.7, label=flower, bins=15)
            # alpha=0.7 → makes bars slightly transparent so overlaps are visible
            # bins=15   → divides data into 15 bars
        ax.set_title(feature)      # Title of each small graph
        ax.set_xlabel('Value')     # X-axis label
        ax.set_ylabel('Frequency') # Y-axis label (how many flowers have this value)
        ax.legend()                # Show legend (Setosa, Versicolor, Virginica)

    plt.tight_layout()  # Auto-adjust spacing between subplots
    # Save the plot as a PNG image file
    plt.savefig('eda_distributions.png', dpi=150, bbox_inches='tight')
    plt.show()  # Display the plot on screen
    print("\n✅ Distribution plot saved as 'eda_distributions.png'")

    # ── PLOT 2: BOXPLOT ───────────────────────────────────────
    # A boxplot shows the spread of data and highlights outliers
    # The box shows the middle 50% of data
    # The line in the middle is the median
    # Dots outside the box are outliers (unusual values)
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))  # 1 row, 4 columns
    fig.suptitle('Boxplots - Feature vs Flower Type', fontsize=14, fontweight='bold')

    # Create one boxplot for each feature
    for ax, feature in zip(axes, features):
        sns.boxplot(
            data=df,        # The dataset to use
            x='flower',     # X-axis → flower type (Setosa, Versicolor, Virginica)
            y=feature,      # Y-axis → measurement value
            palette='Set2', # Color scheme for the 3 flower types
            ax=ax           # Which subplot to draw on
        )
        ax.set_title(feature, fontsize=9)  # Title for each subplot
        ax.set_xlabel('')                  # Remove x-axis label (flower names are clear enough)
        ax.tick_params(axis='x', rotation=15)  # Rotate flower names slightly for readability

    plt.tight_layout()
    plt.savefig('eda_boxplot.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Boxplot saved as 'eda_boxplot.png'")

    # ── PLOT 3: CORRELATION HEATMAP ───────────────────────────
    # A heatmap shows how strongly each pair of features is related
    # Value close to 1.0  → strong positive correlation (both increase together)
    # Value close to -1.0 → strong negative correlation (one increases, other decreases)
    # Value close to 0    → no relationship between features
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        df[features].corr(),  # .corr() calculates correlation between all feature pairs
        annot=True,           # Show the correlation numbers inside each box
        cmap='coolwarm',      # Color scheme: blue=negative, red=positive correlation
        fmt='.2f',            # Show numbers with 2 decimal places
        linewidths=0.5        # Add thin lines between boxes
    )
    plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('eda_heatmap.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Heatmap saved as 'eda_heatmap.png'")

    # ── PLOT 4: PAIRPLOT ──────────────────────────────────────
    # A pairplot creates a grid of scatter plots
    # Each feature is plotted against every other feature
    # This helps us see which features best separate the flower types
    # Diagonal plots show the distribution of each feature (histogram)
    sns.pairplot(
        df[features + ['flower']],  # Use all features + flower type column
        hue='flower',               # Color each point by flower type
        palette='Set2'              # Color scheme
    )
    plt.suptitle('Pairplot of Iris Features', y=1.02, fontsize=14, fontweight='bold')
    plt.savefig('eda_pairplot.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Pairplot saved as 'eda_pairplot.png'")

    print("\n✅ EDA Complete! All 4 plots saved successfully.")


# ── RUN THE FUNCTION ──────────────────────────────────────────
# Only runs when this file is executed directly
if __name__ == "__main__":
    perform_eda()
