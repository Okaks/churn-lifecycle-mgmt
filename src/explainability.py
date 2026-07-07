"""
SHAP Global and Local Explainability.

Implements the model-explainability layer specified in Chapter 3, section 3.4.2
and Equation 3.13 (SHAP feature-contribution decomposition).

Generates:

  outputs/figures/
    shap_global_bar.png       — mean |SHAP| per feature (feature importance)
    shap_global_summary.png   — beeswarm: how each feature pushes predictions
    shap_local_high.png       — waterfall for a high-risk customer
    shap_local_medium.png     — waterfall for a mid-risk customer
    shap_local_low.png        — waterfall for a low-risk customer

  outputs/tables/
    shap_feature_importance.csv — sorted ranking table

Run standalone (after modeling has been executed):
    python -m src.explainability
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import (
    BEST_MODEL_FILE,
    FEATURE_LIST_FILE,
    FIGURES_DIR,
    PROCESSED_DATA_DIR,
    TABLES_DIR,
    TARGET_COLUMN,
)


# ---------------------------------------------------------------------------
# Dark matplotlib theme — matches the dashboard's charcoal + teal palette
# ---------------------------------------------------------------------------
_DARK_BG = "#111827"
_PANEL_BG = "#1F2937"
_GRID = "#374151"
_TEXT = "#F9FAFB"
_MUTED = "#94A3B8"

plt.rcParams.update({
    "figure.facecolor": _DARK_BG,
    "savefig.facecolor": _DARK_BG,
    "axes.facecolor": _PANEL_BG,
    "axes.edgecolor": _GRID,
    "axes.labelcolor": _TEXT,
    "axes.titlecolor": _TEXT,
    "xtick.color": _MUTED,
    "ytick.color": _MUTED,
    "text.color": _TEXT,
    "legend.facecolor": _PANEL_BG,
    "legend.edgecolor": _GRID,
    "legend.labelcolor": _TEXT,
    "grid.color": _GRID,
    "grid.alpha": 0.3,
})


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
def load_artifacts() -> tuple:
    """Load the winning model and the test set."""
    model = joblib.load(BEST_MODEL_FILE)
    X_test = pd.read_parquet(PROCESSED_DATA_DIR / "X_test.parquet")
    y_test = pd.read_parquet(
        PROCESSED_DATA_DIR / "y_test.parquet"
    )[TARGET_COLUMN]
    with open(FEATURE_LIST_FILE, "r", encoding="utf-8") as f:
        feature_names = json.load(f)

    model_name = type(model).__name__
    print(
        f"Loaded {model_name} model, X_test={X_test.shape}, "
        f"{len(feature_names)} features."
    )
    return model, X_test, y_test, feature_names


# ---------------------------------------------------------------------------
# Compute SHAP values
# ---------------------------------------------------------------------------
def compute_shap_values(model, X: pd.DataFrame):
    """Compute SHAP values. shap.Explainer picks TreeExplainer automatically
    for LightGBM, XGBoost, and RandomForest.
    """
    explainer = shap.Explainer(model, X)
    shap_output = explainer(X)

    # For binary classifiers, some SHAP versions return a 3D array
    # (n_samples, n_features, n_classes). Collapse to the positive class.
    if shap_output.values.ndim == 3:
        shap_output = shap_output[:, :, 1]

    return explainer, shap_output


# ---------------------------------------------------------------------------
# Global plots
# ---------------------------------------------------------------------------
def generate_global_bar_plot(shap_output, out_path: Path) -> None:
    plt.figure()
    shap.plots.bar(shap_output, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=_DARK_BG)
    plt.close()
    print(f"Saved global bar plot to {out_path}")


def generate_global_summary_plot(shap_output, out_path: Path) -> None:
    plt.figure()
    shap.plots.beeswarm(shap_output, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=_DARK_BG)
    plt.close()
    print(f"Saved global beeswarm to {out_path}")


# ---------------------------------------------------------------------------
# Local plots — pick sample customers by predicted churn probability
# ---------------------------------------------------------------------------
def pick_sample_customers(model, X: pd.DataFrame) -> dict:
    """Return {tier: (test_set_index, predicted_prob)} for high/medium/low."""
    proba = model.predict_proba(X)[:, 1]

    high_idx = int(np.argmax(proba))
    low_idx = int(np.argmin(proba))
    # Medium: the customer whose probability is closest to 0.5.
    median_idx = int(np.argmin(np.abs(proba - 0.5)))

    return {
        "high": (high_idx, float(proba[high_idx])),
        "medium": (median_idx, float(proba[median_idx])),
        "low": (low_idx, float(proba[low_idx])),
    }


def generate_local_waterfall(
    shap_output, idx: int, tier: str, prob: float, out_path: Path
) -> None:
    plt.figure()
    shap.plots.waterfall(shap_output[idx], max_display=12, show=False)
    plt.title(f"{tier.title()} risk example (P(churn)={prob:.3f})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=_DARK_BG)
    plt.close()
    print(f"Saved {tier}-risk waterfall to {out_path}")


# ---------------------------------------------------------------------------
# Feature importance table
# ---------------------------------------------------------------------------
def save_importance_table(
    shap_output, feature_names: list[str], out_path: Path
) -> pd.DataFrame:
    """Rank features by mean absolute SHAP and print the top of the table."""
    mean_abs = np.abs(shap_output.values).mean(axis=0)
    df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs,
    })
    df = df.sort_values(
        "mean_abs_shap", ascending=False
    ).reset_index(drop=True)
    df.to_csv(out_path, index=False)

    print("\nFeature importance ranking (mean |SHAP|):")
    print(df.to_string(index=False))
    print(f"\nSaved to {out_path}")
    return df


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def run() -> None:
    print("=" * 78)
    print("SHAP Global and Local Explainability")
    print("=" * 78)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    model, X_test, _, feature_names = load_artifacts()

    print("\nComputing SHAP values on test set...")
    _, shap_output = compute_shap_values(model, X_test)
    print(f"SHAP values shape: {shap_output.values.shape}")

    print("\nGenerating global plots...")
    generate_global_bar_plot(
        shap_output, FIGURES_DIR / "shap_global_bar.png"
    )
    generate_global_summary_plot(
        shap_output, FIGURES_DIR / "shap_global_summary.png"
    )

    print("\nSelecting sample customers for local explanations...")
    samples = pick_sample_customers(model, X_test)
    for tier, (idx, prob) in samples.items():
        print(f"  {tier:>6} risk: test index {idx}, P(churn)={prob:.4f}")

    for tier, (idx, prob) in samples.items():
        generate_local_waterfall(
            shap_output,
            idx,
            tier,
            prob,
            FIGURES_DIR / f"shap_local_{tier}.png",
        )

    save_importance_table(
        shap_output,
        feature_names,
        TABLES_DIR / "shap_feature_importance.csv",
    )

    print("\n" + "=" * 78)
    print("SHAP explainability complete.")
    print("=" * 78)


if __name__ == "__main__":
    run()
