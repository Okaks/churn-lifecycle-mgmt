"""
Algorithm 3.1 — Data Preprocessing Pipeline.

Implements the seven-step preprocessing procedure specified in Chapter 3,
section 3.3.4:

  1. Load the engineered customer dataset from PostgreSQL.
  2. Drop administrative columns (RowNumber, CustomerId, Surname).
  3. One-hot encode nominal categories (Geography, Gender).
  4. Ordinal encode ordered categories (Age_Group, Tenure_Group).
  5. Stratified 80/20 train/test split (random_state=42).
  6. Fit StandardScaler on the training continuous features; apply to both
     train and test. Fitting on test data would leak information — forbidden.
  7. Apply SMOTE to the training set only. The test set stays representative
     of the true class distribution so evaluation stays honest.

Outputs (regenerated on every run):
  data/processed/X_train.parquet, X_test.parquet, y_train.parquet, y_test.parquet
  models/scaler.joblib
  models/feature_names.json

Downstream modules (src/modeling.py, Algorithm 3.2) load these directly.

Run standalone:
    python -m src.preprocessing
"""
from __future__ import annotations

import json

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    ADMINISTRATIVE_COLUMNS,
    AGE_GROUP_ORDER,
    CONTINUOUS_COLUMNS,
    FEATURE_LIST_FILE,
    MODELS_DIR,
    ONE_HOT_COLUMNS,
    ORDINAL_COLUMNS,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    SCALER_FILE,
    TABLE_CUSTOMERS,
    TARGET_COLUMN,
    TENURE_GROUP_ORDER,
    TEST_SIZE,
)
from src.database import engine


# ---------------------------------------------------------------------------
# Step 1 — Load
# ---------------------------------------------------------------------------
def load_from_database() -> pd.DataFrame:
    """Read the engineered customer dataset from the customers table."""
    query = f'SELECT * FROM "{TABLE_CUSTOMERS}"'
    df = pd.read_sql(query, engine)
    print(
        f"[1/7] Loaded {len(df):,} rows, {len(df.columns)} columns "
        f"from '{TABLE_CUSTOMERS}'."
    )
    return df


# ---------------------------------------------------------------------------
# Step 2 — Drop administrative columns
# ---------------------------------------------------------------------------
def drop_administrative_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove RowNumber, CustomerId, Surname (non-predictive identifiers)."""
    df = df.drop(columns=ADMINISTRATIVE_COLUMNS)
    print(f"[2/7] Dropped administrative columns: {ADMINISTRATIVE_COLUMNS}")
    return df


# ---------------------------------------------------------------------------
# Step 3 — One-hot encode Geography and Gender
# ---------------------------------------------------------------------------
def one_hot_encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode nominal categories. All levels retained (no drop_first)."""
    before_cols = df.shape[1]
    df = pd.get_dummies(
        df, columns=ONE_HOT_COLUMNS, drop_first=False, dtype=int
    )
    after_cols = df.shape[1]
    print(
        f"[3/7] One-hot encoded {ONE_HOT_COLUMNS}: "
        f"{before_cols} → {after_cols} columns."
    )
    return df


# ---------------------------------------------------------------------------
# Step 4 — Ordinal encode Age_Group and Tenure_Group
# ---------------------------------------------------------------------------
def ordinal_encode(df: pd.DataFrame) -> pd.DataFrame:
    """Map ordered categories to integers, preserving natural order."""
    df["Age_Group"] = pd.Categorical(
        df["Age_Group"], categories=AGE_GROUP_ORDER, ordered=True
    ).codes
    df["Tenure_Group"] = pd.Categorical(
        df["Tenure_Group"], categories=TENURE_GROUP_ORDER, ordered=True
    ).codes

    # A code of -1 means the raw value wasn't in the expected category list.
    # If that happens, fail loudly rather than silently mislabelling rows.
    if (df["Age_Group"] == -1).any() or (df["Tenure_Group"] == -1).any():
        bad_age = df.loc[df["Age_Group"] == -1, "Age_Group"].unique()
        bad_tenure = df.loc[df["Tenure_Group"] == -1, "Tenure_Group"].unique()
        raise ValueError(
            f"Ordinal encoding produced unknown category codes (-1). "
            f"Unexpected Age_Group values: {bad_age}; "
            f"unexpected Tenure_Group values: {bad_tenure}. "
            f"Check that raw values match AGE_GROUP_ORDER and "
            f"TENURE_GROUP_ORDER in src/config.py."
        )

    print(
        f"[4/7] Ordinal encoded {ORDINAL_COLUMNS}: "
        f"Age_Group ({' < '.join(AGE_GROUP_ORDER)}) → 0,1,2; "
        f"Tenure_Group ({' < '.join(TENURE_GROUP_ORDER)}) → 0,1,2."
    )
    return df


# ---------------------------------------------------------------------------
# Step 5 — Stratified 80/20 split
# ---------------------------------------------------------------------------
def stratified_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """80/20 stratified split; random_state fixed for reproducibility."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(
        f"[5/7] Stratified split: "
        f"train={len(X_train):,} ({y_train.mean() * 100:.2f}% churn), "
        f"test={len(X_test):,} ({y_test.mean() * 100:.2f}% churn)."
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Step 6 — Standardise continuous features
# ---------------------------------------------------------------------------
def standardise_continuous(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Z-score standardisation (Chapter 3, Eq. 3.1).

    Only the nine continuous columns declared in config.CONTINUOUS_COLUMNS are
    scaled. Binary flags and encoded categoricals are already on a 0/1 scale
    and are left untouched.
    """
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train[CONTINUOUS_COLUMNS] = scaler.fit_transform(
        X_train[CONTINUOUS_COLUMNS]
    )
    X_test[CONTINUOUS_COLUMNS] = scaler.transform(X_test[CONTINUOUS_COLUMNS])

    # Quick sanity check on scaled training columns.
    means = X_train[CONTINUOUS_COLUMNS].mean().abs().max()
    stds = X_train[CONTINUOUS_COLUMNS].std().sub(1).abs().max()
    print(
        f"[6/7] Standardised {len(CONTINUOUS_COLUMNS)} continuous features "
        f"(train max |mean|={means:.4f}, max |std-1|={stds:.4f})."
    )
    return X_train, X_test, scaler


# ---------------------------------------------------------------------------
# Step 7 — SMOTE on training set only
# ---------------------------------------------------------------------------
def apply_smote(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """SMOTE oversampling on the training set only (Chapter 3, section 3.3.4)."""
    before = y_train.value_counts().sort_index().to_dict()

    smote = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    after = pd.Series(y_res).value_counts().sort_index().to_dict()
    print(
        f"[7/7] SMOTE applied to training set: "
        f"class distribution {before} → {after}."
    )
    return X_res, y_res


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def persist_outputs(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scaler: StandardScaler,
) -> None:
    """Save arrays, scaler, and feature list for downstream modules."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X_train.to_parquet(PROCESSED_DATA_DIR / "X_train.parquet", index=False)
    X_test.to_parquet(PROCESSED_DATA_DIR / "X_test.parquet", index=False)
    pd.DataFrame({TARGET_COLUMN: y_train}).to_parquet(
        PROCESSED_DATA_DIR / "y_train.parquet", index=False
    )
    pd.DataFrame({TARGET_COLUMN: y_test}).to_parquet(
        PROCESSED_DATA_DIR / "y_test.parquet", index=False
    )
    joblib.dump(scaler, SCALER_FILE)

    with open(FEATURE_LIST_FILE, "w", encoding="utf-8") as f:
        json.dump(list(X_train.columns), f, indent=2)

    print("-" * 70)
    print(f"Saved train/test parquet files to {PROCESSED_DATA_DIR}")
    print(f"Saved fitted scaler to {SCALER_FILE}")
    print(
        f"Saved feature list ({len(X_train.columns)} names) to {FEATURE_LIST_FILE}"
    )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def run() -> None:
    """Execute Algorithm 3.1 end-to-end."""
    print("=" * 70)
    print("Algorithm 3.1 — Data Preprocessing Pipeline")
    print("=" * 70)

    df = load_from_database()
    df = drop_administrative_columns(df)
    df = one_hot_encode(df)
    df = ordinal_encode(df)
    X_train, X_test, y_train, y_test = stratified_split(df)
    X_train, X_test, scaler = standardise_continuous(X_train, X_test)
    X_train, y_train = apply_smote(X_train, y_train)

    persist_outputs(X_train, X_test, y_train, y_test, scaler)

    print("=" * 70)
    print(
        f"Preprocessing complete. Final train shape: {X_train.shape}, "
        f"test shape: {X_test.shape}."
    )
    print("=" * 70)


if __name__ == "__main__":
    run()
