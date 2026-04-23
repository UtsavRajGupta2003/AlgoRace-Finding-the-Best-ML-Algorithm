# 🤖 ML Algorithm Comparison Project
### Author: Utsav

---

## 📌 Problem Statement
Apply multiple ML algorithms on the Iris dataset, compare their performance, and identify the best model.

---

## 📁 Project Structure

```
ml_project/
│
├── main.py                  ← Run this to execute everything!
│
├── step1_load_data.py       ← Load & explore dataset
├── step2_eda.py             ← Exploratory Data Analysis
├── step3_preprocessing.py   ← Data cleaning & scaling
├── step4_train_models.py    ← Train all 7 ML algorithms
├── step5_evaluate.py        ← Evaluate & compare models
├── step6_visualize.py       ← Generate all plots/charts
├── step7_summary.py         ← Final summary & results
│
└── README.md                ← You are here!
```

---

## 🛠️ Installation

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

## ▶️ How to Run

### Option 1: Run everything at once
```bash
python main.py
```

### Option 2: Run step by step
```bash
python step1_load_data.py
python step2_eda.py
python step3_preprocessing.py
python step4_train_models.py
python step5_evaluate.py
python step6_visualize.py
python step7_summary.py
```

---

## 🤖 Algorithms Used

| # | Algorithm            | Type           |
|---|----------------------|----------------|
| 1 | Logistic Regression  | Classification |
| 2 | Decision Tree        | Classification |
| 3 | Random Forest        | Classification |
| 4 | SVM                  | Classification |
| 5 | KNN                  | Classification |
| 6 | Naive Bayes          | Classification |
| 7 | Gradient Boosting    | Classification |

---

## 📊 Output Files Generated

| File | Description |
|------|-------------|
| iris_dataset.csv | Raw dataset |
| model_results.csv | Results of all models |
| eda_distributions.png | Feature distributions |
| eda_boxplot.png | Boxplots |
| eda_heatmap.png | Correlation heatmap |
| eda_pairplot.png | Pairplot |
| viz_accuracy.png | Accuracy comparison |
| viz_multi_metric.png | Multi-metric comparison |
| viz_confusion_matrices.png | Confusion matrices |
| viz_roc_auc.png | ROC-AUC comparison |

---

## 📈 Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score

---

*Project built with ❤️ by Utsav*
