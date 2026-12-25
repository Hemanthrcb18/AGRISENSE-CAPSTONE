
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

CLEANED_FILE = DATA_DIR / "cleaned_crop_data.csv"
ORIGINAL_FILE = DATA_DIR / "Crop_recommendation.csv"

if CLEANED_FILE.exists():
    DATA_FILE = CLEANED_FILE
elif ORIGINAL_FILE.exists():
    DATA_FILE = ORIGINAL_FILE
else:
    raise FileNotFoundError(
        "Dataset not found. Place the CSV file inside the data folder."
    )


df = pd.read_csv(DATA_FILE)

FEATURES = [
    "N", "P", "K", "temperature",
    "humidity", "ph", "rainfall"
]

TARGET = "label"

required_columns = FEATURES + [TARGET]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )

df = df[required_columns].copy()

for col in FEATURES:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df[TARGET] = df[TARGET].astype("string").str.strip().str.lower()

df = df.dropna(subset=required_columns)
df = df.drop_duplicates()

df = df[
    np.isfinite(df[FEATURES].to_numpy(dtype=float)).all(axis=1)
]

if df.empty:
    raise ValueError("No valid rows remain after data cleaning.")

X = df[FEATURES]
y = df[TARGET].astype(str)

print("\nDataset:", DATA_FILE.name)
print("Rows used:", len(df))
print("Number of crop classes:", y.nunique())


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


logistic_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

random_forest_model = RandomForestClassifier(
    n_estimators=300,
    criterion="gini",
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)


ensemble_model = VotingClassifier(
    estimators=[
        ("logistic", logistic_model),
        ("random_forest", random_forest_model)
    ],
    voting="soft",
    weights=[1, 1],
    n_jobs=-1
)


print("\nTraining Voting Ensemble...")

ensemble_model.fit(X_train, y_train)

print("Training completed successfully.")


y_pred = ensemble_model.predict(X_test)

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
    labels=ensemble_model.classes_
)

print("\n========== VOTING ENSEMBLE RESULTS ==========")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))


model_path = MODEL_DIR / "voting_ensemble.joblib"

joblib.dump(ensemble_model, model_path)

pd.DataFrame(
    matrix,
    index=ensemble_model.classes_,
    columns=ensemble_model.classes_
).to_csv(
    MODEL_DIR / "voting_ensemble_confusion_matrix.csv"
)

with open(
    MODEL_DIR / "voting_ensemble_classification_report.json",
    "w"
) as file:
    json.dump(report, file, indent=4)

metrics = {
    "model": "Soft Voting Ensemble",
    "accuracy": float(accuracy),
    "training_rows": int(len(X_train)),
    "testing_rows": int(len(X_test)),
    "number_of_classes": int(y.nunique()),
    "features": FEATURES
}

with open(
    MODEL_DIR / "voting_ensemble_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

print("\nModel saved:", model_path)


sample_input = pd.DataFrame([{
    "N": 90,
    "P": 42,
    "K": 43,
    "temperature": 20.8,
    "humidity": 82.0,
    "ph": 6.5,
    "rainfall": 202.9
}])

predicted_crop = ensemble_model.predict(sample_input)[0]

probabilities = ensemble_model.predict_proba(sample_input)[0]

top_three_indices = np.argsort(probabilities)[::-1][:3]

print("\n========== SAMPLE PREDICTION ==========")
print("Recommended crop:", predicted_crop)

print("\nTop 3 crop recommendations:")

for index in top_three_indices:
    crop = ensemble_model.classes_[index]
    score = probabilities[index] * 100

    print(f"{crop}: {score:.2f}%")

print("\nAgriSense Voting Ensemble completed.")
