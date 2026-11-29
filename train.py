"""
Train XGBoost model for Malicious Website Detection (Medium Version)
"""

import os
import sys
import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_auc_score
from tqdm import tqdm

# Add parent so we can import feature_extraction
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from feature_extraction import extract_features

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "urls.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def load_dataset(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"[ERROR] Dataset not found: {path}")
        print("Please put a CSV file named 'urls.csv' inside the data/ folder.")
        print("Required columns: url, label  (label: 0=Benign, 1=Malicious)")
        sys.exit(1)

    df = pd.read_csv(path)
    # Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]

    if "url" not in df.columns or "label" not in df.columns:
        print("[ERROR] CSV must have columns: url, label")
        sys.exit(1)

    # Clean
    df = df.dropna(subset=["url", "label"])
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])]
    df = df.drop_duplicates(subset=["url"])

    print(f"Loaded {len(df)} unique URLs")
    print(f"  Benign   : {(df['label']==0).sum()}")
    print(f"  Malicious: {(df['label']==1).sum()}")
    return df


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    print("\nExtracting features... (this may take time if WHOIS is enabled)")
    feature_list = []
    labels = []
    failed = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Features"):
        feats = extract_features(str(row["url"]))
        if feats is not None:
            feature_list.append(feats)
            labels.append(int(row["label"]))
        else:
            failed += 1

    print(f"Successfully extracted: {len(feature_list)} | Failed: {failed}")
    features_df = pd.DataFrame(feature_list)
    return features_df, labels


def train():
    df = load_dataset(DATA_PATH)
    X, y = build_features(df)

    if len(X) < 50:
        print("[ERROR] Too few samples after feature extraction. Need more data.")
        sys.exit(1)

    # Fill any remaining NaNs
    X = X.fillna(-1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\nTraining XGBoost model...")
    model = XGBClassifier(
        n_estimators=250,
        max_depth=8,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1,
    )

    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # Evaluation
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    try:
        print(f"ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}")
    except Exception:
        pass
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Benign", "Malicious"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Feature importance (top 15)
    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)
    print("\nTop 15 Important Features:")
    print(importance.head(15).to_string(index=False))

    # Save
    model_path = os.path.join(MODEL_DIR, "xgb_model.pkl")
    cols_path = os.path.join(MODEL_DIR, "feature_columns.pkl")
    joblib.dump(model, model_path)
    joblib.dump(list(X.columns), cols_path)

    print(f"\nModel saved → {model_path}")
    print(f"Columns saved → {cols_path}")
    print("Training finished successfully!")


if __name__ == "__main__":
    train()
