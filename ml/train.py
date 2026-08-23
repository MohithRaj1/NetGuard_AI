"""
NetGuard-AI training pipeline.

Loads NSL-KDD, engineers features, trains a baseline model and an XGBoost
model, evaluates both properly (precision/recall/F1 per class, not just
accuracy), fits a SHAP explainer, and saves everything the backend needs.

Run:  python train.py
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from columns import COLUMNS, CATEGORICAL_COLS, to_attack_group

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent.parent / "data"
ARTIFACT_DIR = Path(__file__).parent.parent / "backend" / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def load_split(filename: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / filename, names=COLUMNS)
    df["attack_group"] = df["label"].apply(to_attack_group)
    return df


def build_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """One-hot encode categoricals (fit on train, align test), scale numerics."""
    feature_cols = [c for c in COLUMNS if c not in ("label", "difficulty")]

    train_X = train_df[feature_cols].copy()
    test_X = test_df[feature_cols].copy()

    train_X = pd.get_dummies(train_X, columns=CATEGORICAL_COLS)
    test_X = pd.get_dummies(test_X, columns=CATEGORICAL_COLS)
    # Align test columns to train (unseen categories in test -> all-zero dummy cols)
    test_X = test_X.reindex(columns=train_X.columns, fill_value=0)

    numeric_cols = [c for c in train_X.columns if train_X[c].dtype != bool]
    scaler = StandardScaler()
    train_X[numeric_cols] = scaler.fit_transform(train_X[numeric_cols])
    test_X[numeric_cols] = scaler.transform(test_X[numeric_cols])

    return train_X.astype(float), test_X.astype(float), scaler, list(train_X.columns)


def main():
    t0 = time.time()
    print("Loading NSL-KDD...")
    train_df = load_split("KDDTrain+.txt")
    test_df = load_split("KDDTest+.txt")

    print(f"Train rows: {len(train_df)}  Test rows: {len(test_df)}")
    print("Class distribution (train):")
    print(train_df["attack_group"].value_counts())

    print("\nBuilding features (encode + scale)...")
    X_train, X_test, scaler, feature_names = build_features(train_df, test_df)

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df["attack_group"])
    y_test = label_encoder.transform(
        test_df["attack_group"].apply(lambda g: g if g in label_encoder.classes_ else "unknown")
        if "unknown" in label_encoder.classes_ else test_df["attack_group"]
    )
    class_names = list(label_encoder.classes_)
    print(f"Classes: {class_names}")

    # ---- Baseline: Logistic Regression ----
    print("\nTraining baseline (Logistic Regression)...")
    baseline = LogisticRegression(max_iter=200, n_jobs=-1)
    baseline.fit(X_train, y_train)
    base_preds = baseline.predict(X_test)
    base_f1 = f1_score(y_test, base_preds, average="macro")
    print(f"Baseline macro-F1: {base_f1:.4f}")

    # ---- Main model: XGBoost ----
    print("\nTraining main model (XGBoost)...")
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.15,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=len(class_names),
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    macro_f1 = f1_score(y_test, preds, average="macro")
    report = classification_report(y_test, preds, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y_test, preds).tolist()

    print(f"\nXGBoost macro-F1: {macro_f1:.4f}")
    print(classification_report(y_test, preds, target_names=class_names))

    # ---- Comparison model kept for the dashboard's "model comparison" panel ----
    print("Training comparison model (Random Forest)...")
    rf = RandomForestClassifier(n_estimators=200, max_depth=16, n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    rf_f1 = f1_score(y_test, rf_preds, average="macro")
    print(f"Random Forest macro-F1: {rf_f1:.4f}")

    # ---- SHAP explainer (TreeExplainer works natively on XGBoost) ----
    print("\nFitting SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(model)
    # Sanity-check on a small slice so we fail fast if something's misaligned
    _ = explainer.shap_values(X_test.iloc[:5])
    print("SHAP explainer OK.")

    # ---- Save every artifact the FastAPI backend needs ----
    joblib.dump(model, ARTIFACT_DIR / "model.joblib")
    joblib.dump(scaler, ARTIFACT_DIR / "scaler.joblib")
    joblib.dump(label_encoder, ARTIFACT_DIR / "label_encoder.joblib")
    joblib.dump(explainer, ARTIFACT_DIR / "explainer.joblib")

    # A slice of real, fully-preprocessed test rows the backend replays as
    # "live traffic" over the WebSocket, plus their true labels for display.
    sim_slice = X_test.iloc[:400].reset_index(drop=True)
    sim_labels = [class_names[i] for i in y_test[:400]]
    sim_slice.to_csv(ARTIFACT_DIR / "sim_traffic.csv", index=False)
    with open(ARTIFACT_DIR / "sim_labels.json", "w") as f:
        json.dump(sim_labels, f)

    with open(ARTIFACT_DIR / "metadata.json", "w") as f:
        json.dump(
            {
                "feature_names": feature_names,
                "class_names": class_names,
                "metrics": {
                    "baseline_logreg_macro_f1": round(base_f1, 4),
                    "random_forest_macro_f1": round(rf_f1, 4),
                    "xgboost_macro_f1": round(macro_f1, 4),
                    "classification_report": report,
                    "confusion_matrix": cm,
                },
                "trained_rows": len(train_df),
                "tested_rows": len(test_df),
            },
            f,
            indent=2,
        )

    print(f"\nArtifacts saved to {ARTIFACT_DIR}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
