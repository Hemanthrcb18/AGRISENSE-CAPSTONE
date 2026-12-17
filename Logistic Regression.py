import pandas as pd
import numpy as np
import sklearn
import joblib
print("All libraries loaded successfully!")


# ============================================================
# AGRISENSE - MODEL 1: LOGISTIC REGRESSION
# Crop Recommendation using Soil and Environmental Parameters
# ============================================================

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

CLEANED_DATA = DATA_DIR / "cleaned_crop_data.csv"
ORIGINAL_DATA = DATA_DIR / "Crop_recommendation.csv"

MODEL_PATH = MODEL_DIR / "logistic_regression.joblib"
CONFUSION_PATH = MODEL_DIR / "logistic_confusion_matrix.csv"
REPORT_PATH = MODEL_DIR / "logistic_classification_report.json"
METRICS_PATH = MODEL_DIR / "logistic_metrics.json"

FEATURES = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall"
]

TARGET = "label"

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():

    if CLEANED_DATA.exists():
        data_path = CLEANED_DATA

    elif ORIGINAL_DATA.exists():
        data_path = ORIGINAL_DATA

    else:
        raise FileNotFoundError(
            "Dataset not found!\n"
            "Place Crop_recommendation.csv in the project folder."
        )

    print("\nLoading dataset...")
    print("Dataset location:", data_path)

    df = pd.read_csv(data_path)

    print("Dataset loaded successfully!")
    print("Original dataset shape:", df.shape)

    return df


# ============================================================
# 3. DATA VALIDATION AND CLEANING
# ============================================================

def clean_dataset(df):

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}"
        )

    # Keep only the required columns
    df = df[required_columns].copy()

    # Convert input features into numeric values
    for column in FEATURES:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Clean crop labels
    df[TARGET] = (
        df[TARGET]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Remove rows with missing values
    df = df.dropna(subset=required_columns)

    # Remove exact duplicate records
    duplicate_count = df.duplicated().sum()
    df = df.drop_duplicates()

    # Ensure all feature values are finite
    finite_mask = np.isfinite(
        df[FEATURES].to_numpy(dtype=float)
    ).all(axis=1)

    df = df.loc[finite_mask].copy()

    if df.empty:
        raise ValueError(
            "No valid records remain after data cleaning."
        )

    if df[TARGET].nunique() < 2:
        raise ValueError(
            "At least two crop categories are required."
        )

    print("\nData cleaning completed.")
    print("Duplicates removed:", duplicate_count)
    print("Final dataset shape:", df.shape)
    print("Number of crop categories:", df[TARGET].nunique())

    return df


# ============================================================
# 4. SEPARATE INPUT FEATURES AND TARGET
# ============================================================

def prepare_data(df):

    X = df[FEATURES]
    y = df[TARGET]

    print("\nInput feature shape:", X.shape)
    print("Target shape:", y.shape)

    return X, y


# ============================================================
# 5. SPLIT DATASET INTO TRAINING AND TESTING
# ============================================================

def split_data(X, y):

    # Check that every crop category has enough records
    class_counts = y.value_counts()

    if class_counts.min() < 2:
        raise ValueError(
            "Every crop category needs at least two records "
            "for stratified train-test splitting."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nDataset splitting completed.")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    return X_train, X_test, y_train, y_test


# ============================================================
# 6. BUILD LOGISTIC REGRESSION MODEL
# ============================================================

def build_model():

    model = Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ))
    ])

    print("\nLogistic Regression model created.")

    return model


# ============================================================
# 7. TRAIN MODEL
# ============================================================

def train_model(model, X_train, y_train):

    print("\nTraining Logistic Regression...")

    model.fit(X_train, y_train)

    print("Model training completed successfully!")

    return model


# ============================================================
# 8. EVALUATE MODEL
# ============================================================

def evaluate_model(model, X_test, y_test):

    print("\nGenerating predictions...")

    y_pred = model.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=model.classes_
    )

    print("\n" + "=" * 55)
    print("       LOGISTIC REGRESSION RESULTS")
    print("=" * 55)

    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(matrix)

    metrics = {
        "model": "Logistic Regression",
        "accuracy": round(float(accuracy), 4),
        "precision_macro": round(
            float(report["macro avg"]["precision"]), 4
        ),
        "recall_macro": round(
            float(report["macro avg"]["recall"]), 4
        ),
        "f1_macro": round(
            float(report["macro avg"]["f1-score"]), 4
        )
    }

    return metrics, report, matrix


# ============================================================
# 9. SAVE MODEL AND EVALUATION RESULTS
# ============================================================

def save_results(model, metrics, report, matrix):

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save trained model
    joblib.dump(model, MODEL_PATH)

    # Save confusion matrix
    confusion_df = pd.DataFrame(
        matrix,
        index=model.classes_,
        columns=model.classes_
    )

    confusion_df.to_csv(CONFUSION_PATH)

    # Save classification report
    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    # Save overall evaluation metrics
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nModel and results saved successfully.")

    print("Model:", MODEL_PATH)
    print("Confusion matrix:", CONFUSION_PATH)
    print("Classification report:", REPORT_PATH)
    print("Evaluation metrics:", METRICS_PATH)


# ============================================================
# 10. TEST MODEL WITH SAMPLE INPUT
# ============================================================

def test_sample(model):

    # Sample soil and environmental measurements
    sample = pd.DataFrame(
        [[90, 42, 43, 20.8, 82.0, 6.5, 202.9]],
        columns=FEATURES
    )

    prediction = model.predict(sample)[0]

    print("\n" + "=" * 55)
    print("             SAMPLE PREDICTION")
    print("=" * 55)

    print("Input parameters:")
    print(sample.to_string(index=False))

    print("\nRecommended crop:", prediction)

    # Show the model's class scores
    scores = model.predict_proba(sample)[0]

    top_indices = np.argsort(scores)[::-1][:3]

    print("\nTop 3 model scores:")

    for index in top_indices:

        crop = model.classes_[index]
        score = scores[index] * 100

        print(f"{crop}: {score:.2f}%")

    print(
        "\nNote: These scores represent model-estimated "
        "class probabilities, not guaranteed crop success."
    )


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

def main():

    print("\n")
    print("=" * 55)
    print("       AGRISENSE - LOGISTIC REGRESSION")
    print("=" * 55)

    # Load and clean data
    df = load_dataset()
    df = clean_dataset(df)

    # Prepare features and target
    X, y = prepare_data(df)

    # Split dataset
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Build model
    model = build_model()

    # Train model
    model = train_model(model, X_train, y_train)

    # Evaluate model
    metrics, report, matrix = evaluate_model(
        model,
        X_test,
        y_test
    )

    # Save model and results
    save_results(
        model,
        metrics,
        report,
        matrix
    )

    # Test sample input
    test_sample(model)

    print("\n" + "=" * 55)
    print("LOGISTIC REGRESSION EXECUTED SUCCESSFULLY!")
    print("=" * 55)


if __name__ == "__main__":
    main()




