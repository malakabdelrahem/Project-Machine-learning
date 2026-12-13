# ML Capstone Project: Estimating Obesity Levels

A complete machine learning pipeline (data cleaning, EDA, preprocessing, three models and evaluation) on the
UCI *Estimation of Obesity Levels Based on Eating Habits and Physical Condition* dataset
([source](https://archive.ics.uci.edu/dataset/544)).

| Task | Model | Target | Test result | Validation (5-fold, training set) |
|---|---|---|---|---|
| Regression | Linear Regression | `Weight` (kg) | R² = 0.593, RMSE = 16.94 kg, MSE = 286.83 | R² = 0.561 |
| Classification | Logistic Regression | Overweight/obese (0/1) | Accuracy 86.8%, precision 89.9%, recall 92.5% (baseline 73.7%) | Accuracy = 0.895 |
| Clustering | K-Means (K = 5) | none | Silhouette = 0.197 | not applicable |

## Data
2,111 rows and 17 columns (2,087 after removing 24 duplicates). Most rows are synthetic (SMOTE), so scores are
probably optimistic compared with real-world data.

## Avoiding data leakage
* **Regression** does not use `BMI` (computed from Weight) or the obesity-level label.
* **Classification** does not use `Weight` or `Height` (together they define BMI, which defines the label).
* Duplicates are removed before the train/test split.
* **Scaling and validation:** the `StandardScaler` and the model are combined in a scikit-learn `Pipeline`, and
  cross-validation is run on the pipeline using the unscaled training data. In every fold the scaler is fitted on the
  training fold only, so the validation fold never influences the preprocessing. The test set is used once, for the
  final evaluation.

## Repository structure
```
Project-Machine-learning/
├── data/                 # dataset (CSV)
├── notebooks/            # Project_Machine_Learning.ipynb
├── README.md
└── project_report.pdf
```

## How to run
1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```
2. Make sure `ObesityDataSet_raw_and_data_sinthetic.csv` is in `data/`.
3. In the notebook, change the path in the loading cell to `data/ObesityDataSet_raw_and_data_sinthetic.csv`
   (the Colab version reads from `/content/`).
4. Run `jupyter notebook notebooks/Project_Machine_Learning.ipynb` and choose **Restart and run all**.

## Links
* Final report: [project_report.pdf](https://github.com/malakabdelrahem/Project-Machine-learning/blob/main/project_report.pdf)
* Google Colab notebook: https://colab.research.google.com/drive/1Xhec8GrqT1IbxVk0aIoeXEtooen0Yf1b?usp=sharing
