from pathlib import Path
import json

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "agricast_features.csv"
MODEL_PATH = BASE_DIR / "models" / "agricast_lightgbm_return.pkl"
FEATURE_PATH = BASE_DIR / "models" / "features.json"

OUTPUT_DIR = BASE_DIR / "outputs" / "shap"
IMPORTANCE_PATH = OUTPUT_DIR / "feature_importance.csv"
SUMMARY_PATH = OUTPUT_DIR / "shap_summary.png"


def main():
    print("=" * 70)
    print("AGRICAST SHAP EXPLAINABILITY")
    print("=" * 70)

    # Load model
    model = joblib.load(MODEL_PATH)

    # Load feature names
    with open(FEATURE_PATH, "r") as f:
        features = json.load(f)

    # Load processed data
    df = pd.read_csv(DATA_PATH)

    # Keep only features used by the model
    X = df[features].copy()

    # Restore categorical columns
    categorical_features = [
        "state",
        "district",
        "market",
        "variety"
    ]

    for col in categorical_features:
        if col in X.columns:
            X[col] = X[col].astype("category")

    # Use a sample to keep SHAP computation efficient
    sample_size = min(2000, len(X))
    X_sample = X.sample(
        n=sample_size,
        random_state=42
    )

    print("Rows used for SHAP:", len(X_sample))
    print("Features:", len(features))

    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)

    # Calculate SHAP values
    shap_values = explainer.shap_values(X_sample)

    # Global feature importance
    importance = pd.DataFrame({
        "feature": features,
        "mean_abs_shap": abs(shap_values).mean(axis=0)
    })

    importance = importance.sort_values(
        "mean_abs_shap",
        ascending=False
    )

    # Save importance
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    importance.to_csv(
        IMPORTANCE_PATH,
        index=False
    )

    # SHAP summary plot
    plt.figure()

    shap.summary_plot(
        shap_values,
        X_sample,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        SUMMARY_PATH,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("\nTop features:")
    print(importance.head(10).to_string(index=False))

    print("\nSHAP outputs saved:")
    print(IMPORTANCE_PATH)
    print(SUMMARY_PATH)

    print("\nSHAP EXPLAINABILITY COMPLETE")


if __name__ == "__main__":
    main()