from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    make_scorer
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "logistic_regression_model.joblib"

# Configuration
RANDOM_STATE = 42
TEST_SIZE = 0.20
CLASSIFICATION_THRESHOLD = 0.35

TARGET_COLUMN = "Attrition"

DROP_COLUMNS = [
    "EmployeeCount",
    "Over18",
    "StandardHours",
    "EmployeeNumber"
]

PARAM_GRID = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}


def main():

    # Load dataset
    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    # Separate features and target
    y = df[TARGET_COLUMN]

    X = df.drop(columns=[TARGET_COLUMN] + DROP_COLUMNS, errors="ignore")

    if y.isna().any():
        raise ValueError("Target column contains missing values.")

    if X.empty:
        raise ValueError("No features available for training.")

    # Identify numerical and categorical features
    numerical_features = X.select_dtypes(include=["number"]).columns.tolist()

    categorical_features = X.select_dtypes(include=["str", "object", "category"]).columns.tolist()

    print(f"Numerical features: {len(numerical_features)}")
    print(f"Categorical features: {len(categorical_features)}")

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numerical_features
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    # Pipeline
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE
                )
            )
        ]
    )

    # Cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Hyperparameter tuning
    print("\nStarting Logistic Regression GridSearchCV...")

    f1_scorer = make_scorer(
        f1_score,
        pos_label="Yes"
    )

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=PARAM_GRID,
        scoring=f1_scorer,
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    final_model = grid_search.best_estimator_

    print("\nBest parameters:", grid_search.best_params_)
    print(f"Best CV F1-score: {grid_search.best_score_:.4f}")

    # Test-set evaluation
    yes_index = list(final_model.classes_).index("Yes")

    y_test_probability = final_model.predict_proba(X_test)[:, yes_index]

    y_test_prediction = np.where(
        y_test_probability >= CLASSIFICATION_THRESHOLD,
        "Yes",
        "No"
    )

    print("\nTest-set evaluation")
    print(f"Threshold: {CLASSIFICATION_THRESHOLD}")
    print(f"Accuracy: {accuracy_score(y_test, y_test_prediction):.4f}")
    print(f"Precision: {precision_score(y_test, y_test_prediction, pos_label='Yes'):.4f}")
    print(f"Recall: {recall_score(y_test, y_test_prediction, pos_label='Yes'):.4f}")
    print(f"F1-score: {f1_score(y_test, y_test_prediction, pos_label='Yes'):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_test_probability):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_test_prediction, labels=["No", "Yes"]))

    print("\nClassification Report:")
    print(classification_report(y_test, y_test_prediction))

    # Save trained model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(final_model, MODEL_PATH)

    print(f"\nModel saved successfully: {MODEL_PATH}")


if __name__ == "__main__":
    main()