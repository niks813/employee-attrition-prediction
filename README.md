# Employee Attrition Prediction

## Overview

This project uses Machine Learning to predict employee attrition based on workforce-related characteristics. It explores employee data, identifies patterns associated with attrition, compares classification models, and develops a Logistic Regression pipeline to estimate employee attrition risk.

The project demonstrates an end-to-end classification workflow, including data preprocessing, model evaluation, decision-threshold selection, and risk profiling.

## Problem Statement

Employee attrition can affect workforce planning, recruitment costs, and organizational stability.

The objective of this project is to build a classification model that identifies employees who may be at risk of leaving, helping demonstrate how predictive analytics can support data-informed HR decisions.

## Dataset

- **Dataset:** [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/uniabhi/ibm-hr-analytics-employee-attrition-performance)
- **Records:** 1,470 employees
- **Features:** 34 input features
- **Target:** Attrition (Yes/No)

The dataset contains employee-related information such as age, department, job role, job satisfaction, monthly income, overtime, and years at the company.

## Feature value table:

| **Feature** | **Meaning of values** |
| :-- | :-- |
| Education |1: Below College, 2: College, 3: Bachelor, 4: Master, 5: Doctor |
| EnvironmentSatisfaction | 1: Low, 2: Medium, 3: High, 4: Very High |
| JobInvolvement | 1: Low, 2: Medium, 3: High, 4: Very High |
| JobSatisfaction | 1: Low, 2: Medium, 3: High, 4: Very High |
| PerformanceRating | 1: Low, 2: Good, 3: Excellent, 4: Outstanding |
| RelationshipSatisfaction | 1: Low, 2: Medium, 3: High, 4: Very High |
| WorkLifeBalance | 1: Bad, 2: Good, 3: Better, 4: Best |

These numerical values represent ordinal categories rather than continuous measurements.

The dataset is not included in this repository.

## Project Workflow

1. **Exploratory Data Analysis**
- Examined attrition distribution and employee characteristics.
- Investigated relationships between features and attrition.
- Visualized important patterns and correlations.

2. **Data Preprocessing**
- Removed irrelevant and constant columns.
- Scaled numerical features using StandardScaler.
- Encoded categorical features using OneHotEncoder.
- Used a stratified 80/20 train-test split.

3. **Model Comparison**
- Logistic Regression
- Class-weighted Logistic Regression
- Random Forest

4. **Hyperparameter Tuning**
- Applied GridSearchCV with stratified five-fold cross-validation.
- Selected Logistic Regression with C = 1 based on F1-score.

5. **Threshold Selection**
- Evaluated classification thresholds using out-of-fold predictions.
- Selected a threshold of 0.35 to balance precision and recall.

6. **Attrition Risk Profiling**
- Grouped employees into Low, Medium, and High risk categories using predicted probabilities.
- Explored workforce characteristics across risk groups.

## Final Model Performance

the final model was evaluated on a held-out test set.

**Model:** Logistic Regression (C = 1)
**Classification threshold:** 0.35

| **Metric** | **Test score** |
| :-- | :-- |
| Accuracy | 0.8367 |
| Precision | 0.4884 |
| Recall | 0.4468 |
| F1-score | 0.4667 |
| ROC-AUC | 0.8115 |

**Cross-validation F1-score:** 0.5610

The difference between cross-validation and test F1-scores highlights the challenges of generalization on an imbalanced dataset. The model is an exploratory predictive tool, not a definitive employee attrition assessment.

## Attrition Risk Categories

Predicted probabilities are grouped into three risk categories:

| **Risk Category** | **Probability** |
| :-- | :-- |
| Low | Below 0.30 |
| Medium | 0.30 to below 0.60 |
| High | 0.60 or above |

These categories are separate from the 0.35 classification threshold used to predict the final Yes/No label.

## Repository Structure
```
employee-attrition-prediction/
│
├── reports/
│   └── figures/
│
├── src/
│   ├── train.py
│   └── predict.py
│
│
├── data/ -- Excluded from the git
├── models/ -- Excluded from the git
├── predictions/ -- Excluded from the git
│
├── employee_attrition_analysis.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```
The dataset, trained model artifacts, and generated prediction files are excluded from version control.

## Installation and Usage

1. **Clone the repository**
```
git clone https://github.com/niks813/employee-attrition-prediction.git
cd employee-attrition-prediction
```
2. **Create a virtual environment**
```
python -m venv .venv
```
Activate it on Windows(Command Prompt):
```
.venv\Scripts\activate.bat
```
Activate it on Windows(Powershell):
```
.venv\Scripts\Activate.ps1
```
3. **Install dependencies**
```
pip install -r requirements.txt
```
4. **Add the dataset**

Place the IBM HR Analytics dataset at:
```
data/WA_Fn-UseC_-HR-Employee-Attrition.csv
```
5. **Train the model**
```
python src/train.py
```
The fitted preprocessing and classification pipeline is saved to:
```
models/logistic_regression_model.joblib
```
6. **Generate predictions**

Prepare a CSV containing employee feature columns, without the Attrition target column.

Run:
```
python src/predict.py --input data/new_employees.csv
```
Predictions are saved in the `predictions/` directory.

## Technology Stack

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Persistence:** Joblib
- **Development Environment:** Jupyter Notebook, Visual Studio Code
- **Version Control:** Git and GitHub

## Limitations

- The dataset is relatively small and imbalanced.
- Attrition prediction performance is limited, particularly for identifying employees who leave.
- Risk categories are based on model probabilities and are not calibrated estimates of actual attrition likelihood.
- Observed associations do not establish causal relationships.
- Predictions should not be used as the sole basis for employee-related decisions.

## Disclaimer

This project is intended for educational and portfolio purposes. Predictions are exploratory and should not be used to make employment decisions about individual employees.