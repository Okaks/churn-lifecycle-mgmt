"""
Batch Inference and Scoring.

Applies the winning model to every customer in the customers table:

  1. Load original customers from PostgreSQL.
  2. Apply preprocessing (drop admin, encode, standardise using saved scaler).
     No SMOTE, no split — this is scoring, not training.
  3. Predict churn probability for every customer.
  4. Assign risk tier via Chapter 3, Algorithm 3.2, step 6:
     High >= 0.70, Medium >= 0.40, Low otherwise.
  5. Compute SHAP values for every customer.
  6. Truncate the predictions and shap_values tables.
  7. Insert one row per customer into each.

This populates the data the dashboard reads for the Portfolio Overview,
Customer Risk Explorer, and SHAP Explainability tabs (Chapter 3, section 3.5.4).

Run standalone (after modeling has been executed):
    python -m src.inference
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import shap
from sqlalchemy import insert, text

from src.config import (
    ADMINISTRATIVE_COLUMNS,
    AGE_GROUP_ORDER,
    BEST_MODEL_FILE,
    CONTINUOUS_COLUMNS,
    FEATURE_LIST_FILE,
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    ONE_HOT_COLUMNS,
    RISK_TIERS,
    SCALER_FILE,
    TABLE_CUSTOMERS,
    TABLE_PREDICTIONS,
    TABLE_SHAP_VALUES,
    TARGET_COLUMN,
    TENURE_GROUP_ORDER,
)
from src.database import engine, predictions
from src.database import shap_values as shap_values_table


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
def load_artifacts() -> tuple:
    """Load winning model, fitted scaler, and feature name list."""
    model = joblib.load(BEST_MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    with open(FEATURE_LIST_FILE, "r", encoding="utf-8") as f:
        feature_names = json.load(f)
    print(
        f"Loaded {type(model).__name__} model, fitted scaler, "
        f"and {len(feature_names)} feature names."
    )
    return model, scaler, feature_names


def load_all_customers() -> pd.DataFrame:
    """Read every customer from the customers table."""
    df = pd.read_sql(f'SELECT * FROM "{TABLE_CUSTOMERS}"', engine)
    print(f"Loaded {len(df):,} customers from '{TABLE_CUSTOMERS}'.")
    return df


# ---------------------------------------------------------------------------
# Preprocess for inference (no SMOTE, no split)
# ---------------------------------------------------------------------------
def preprocess_for_inference(
    df: pd.DataFrame, scaler, feature_names: list[str]
) -> tuple[np.ndarray, pd.DataFrame]:
    """Apply the same encoding + scaling as training, without SMOTE/split.

    Returns (customer_ids, X) where X is a DataFrame in canonical feature order.
    """
    customer_ids = df["CustomerId"].to_numpy()

    df = df.drop(columns=ADMINISTRATIVE_COLUMNS)
    if TARGET_COLUMN in df.columns:
        df = df.drop(columns=[TARGET_COLUMN])

    df = pd.get_dummies(
        df, columns=ONE_HOT_COLUMNS, drop_first=False, dtype=int
    )
    df["Age_Group"] = pd.Categorical(
        df["Age_Group"], categories=AGE_GROUP_ORDER, ordered=True
    ).codes
    df["Tenure_Group"] = pd.Categorical(
        df["Tenure_Group"], categories=TENURE_GROUP_ORDER, ordered=True
    ).codes

    # Align columns to training order; fill any missing dummy with 0.
    df = df.reindex(columns=feature_names, fill_value=0)

    df = df.copy()
    df[CONTINUOUS_COLUMNS] = scaler.transform(df[CONTINUOUS_COLUMNS])

    return customer_ids, df


# ---------------------------------------------------------------------------
# Risk tier assignment — Chapter 3, Algorithm 3.2, step 6
# ---------------------------------------------------------------------------
def assign_risk_tier(prob: float) -> str:
    if prob >= HIGH_RISK_THRESHOLD:
        return RISK_TIERS["HIGH"]
    if prob >= MEDIUM_RISK_THRESHOLD:
        return RISK_TIERS["MEDIUM"]
    return RISK_TIERS["LOW"]


# ---------------------------------------------------------------------------
# SHAP values for the full customer set
# ---------------------------------------------------------------------------
def compute_shap(model, X: pd.DataFrame, background_size: int = 200):
    """Compute SHAP values. Uses a small background sample for efficiency."""
    background = X.sample(
        min(background_size, len(X)), random_state=42
    )
    explainer = shap.Explainer(model, background)
    output = explainer(X)
    # Collapse 3D output (some SHAP versions) to positive class.
    if output.values.ndim == 3:
        output = output[:, :, 1]
    return output


# ---------------------------------------------------------------------------
# Write to Postgres
# ---------------------------------------------------------------------------
def write_predictions(
    customer_ids: np.ndarray,
    probas: np.ndarray,
    tiers: list[str],
    model_version: str,
    timestamp: datetime,
) -> None:
    """Truncate and repopulate the predictions table."""
    rows = [
        {
            "customer_id": int(cid),
            "churn_probability": float(prob),
            "risk_tier": tier,
            "model_version": model_version,
            "predicted_at": timestamp,
        }
        for cid, prob, tier in zip(customer_ids, probas, tiers)
    ]
    with engine.begin() as conn:
        conn.execute(
            text(
                f'TRUNCATE "{TABLE_PREDICTIONS}" '
                f'RESTART IDENTITY CASCADE'
            )
        )
        # Chunk to keep parameter counts comfortably under Postgres' 65535 limit.
        for start in range(0, len(rows), 1000):
            conn.execute(insert(predictions), rows[start : start + 1000])
    print(f"Wrote {len(rows):,} rows to '{TABLE_PREDICTIONS}'.")


def write_shap_values(
    customer_ids: np.ndarray,
    shap_output,
    feature_names: list[str],
    timestamp: datetime,
) -> None:
    """Truncate and repopulate the shap_values table (JSONB per customer)."""
    base_values = np.array(shap_output.base_values)
    if base_values.ndim == 0:
        base_values = np.full(len(customer_ids), float(base_values))

    rows = [
        {
            "customer_id": int(cid),
            "feature_contributions": {
                fname: float(sval)
                for fname, sval in zip(feature_names, shap_output.values[i])
            },
            "base_value": float(base_values[i]),
            "computed_at": timestamp,
        }
        for i, cid in enumerate(customer_ids)
    ]

    with engine.begin() as conn:
        conn.execute(
            text(f'TRUNCATE "{TABLE_SHAP_VALUES}" RESTART IDENTITY')
        )
        for start in range(0, len(rows), 500):
            conn.execute(
                insert(shap_values_table), rows[start : start + 500]
            )
    print(f"Wrote {len(rows):,} rows to '{TABLE_SHAP_VALUES}'.")


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_tier_summary(probas: np.ndarray, tiers: list[str]) -> None:
    df = pd.DataFrame({"prob": probas, "tier": tiers})
    order = [RISK_TIERS["HIGH"], RISK_TIERS["MEDIUM"], RISK_TIERS["LOW"]]
    print("\nRisk tier distribution:")
    print(f"  {'Tier':<12} {'Count':>7}  {'Share':>7}  {'Avg P(churn)':>15}")
    print("  " + "-" * 50)
    for tier in order:
        subset = df[df["tier"] == tier]
        n = len(subset)
        share = n / len(df) * 100
        avg_p = subset["prob"].mean() if n else 0.0
        print(
            f"  {tier:<12} {n:>7,}  {share:>6.2f}%  {avg_p:>15.4f}"
        )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def run() -> None:
    print("=" * 78)
    print("Batch Inference and Scoring")
    print("=" * 78)

    model, scaler, feature_names = load_artifacts()
    df = load_all_customers()

    print("\nPreprocessing for inference (no SMOTE, no split)...")
    customer_ids, X = preprocess_for_inference(df, scaler, feature_names)
    print(f"Prepared feature matrix: {X.shape}")

    print("\nPredicting churn probability for all customers...")
    probas = model.predict_proba(X)[:, 1]

    print("Assigning risk tiers...")
    tiers = [assign_risk_tier(p) for p in probas]
    print_tier_summary(probas, tiers)

    print(
        "\nComputing SHAP values for all customers "
        "(this may take 30-90 seconds)..."
    )
    shap_output = compute_shap(model, X)
    print(f"SHAP values shape: {shap_output.values.shape}")

    timestamp = datetime.now(timezone.utc)
    model_version = (
        f"{type(model).__name__}-{timestamp.strftime('%Y%m%d-%H%M%S')}"
    )

    print(f"\nWriting to Neon Postgres (model_version={model_version})...")
    write_predictions(customer_ids, probas, tiers, model_version, timestamp)
    write_shap_values(customer_ids, shap_output, feature_names, timestamp)

    print("=" * 78)
    print("Batch inference complete.")
    print("=" * 78)


if __name__ == "__main__":
    run()
