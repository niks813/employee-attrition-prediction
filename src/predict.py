from pathlib import Path
import argparse

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "logistic_regression_model.joblib"
OUTPUT_DIR = PROJECT_ROOT / "predictions"

CLASSIFICATION_THRESHOLD = 0.35

TARGET_COLUMN = "Attrition"

DROP_COLUMNS = [
    "EmployeeCount",
    "Over18",
    "StandardHours",
    "EmployeeNumber"
]


def main():
    parser = argparse.ArgumentParser(
        description="Predict employee attrition using a trained pipeline."
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the input employee CSV file."
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. "
            "Run src/train.py first."
        )

    print("Loading input data...")
    df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError("Input CSV contains no employee records.")

    if TARGET_COLUMN in df.columns:
        raise ValueError("Input data must not contain the Attrition target column.")

    print(f"Input shape: {df.shape}")

    model = joblib.load(MODEL_PATH)

    expected_features = model.feature_names_in_.tolist()

    missing_columns = [
        column for column in expected_features
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required feature columns: {missing_columns}")

    X = df[expected_features].copy()

    print("Generating predictions...")

    classes = list(model.classes_)
    yes_index = classes.index("Yes")

    probabilities = model.predict_proba(X)[:, yes_index]

    predictions = np.where(
        probabilities >= CLASSIFICATION_THRESHOLD,
        "Yes",
        "No"
    )

    risk_categories = np.select(
        [
            probabilities < 0.30,
            probabilities < 0.60
        ],
        [
            "Low",
            "Medium"
        ],
        default="High"
    )

    results = df.copy()

    results["Attrition_Probability"] = probabilities
    results["Predicted_Attrition"] = predictions
    results["Risk_Category"] = risk_categories

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"{input_path.stem}_predictions.csv"

    results.to_csv(output_path, index=False)

    print("\nPrediction summary")
    print("------------------")
    print(f"Total employees: {len(results)}")
    print(f"Predicted attrition: {(predictions == 'Yes').sum()}")
    print(f"Predicted no attrition: {(predictions == 'No').sum()}")

    print("\nRisk category distribution:")
    print(results["Risk_Category"].value_counts())

    print(f"\nPredictions saved to: {output_path}")


if __name__ == "__main__":
    main()