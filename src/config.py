"""
Project configuration.

Centralises every constant declared in Chapter 3 so that the pipeline, the
API, and the dashboard read from one source of truth. If you change a
threshold or path here, every downstream module picks it up.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"

RAW_DATASET_FILE = RAW_DATA_DIR / "Churn_Modelling_Engineered.csv"
BEST_MODEL_FILE = MODELS_DIR / "churn_model.joblib"
SCALER_FILE = MODELS_DIR / "scaler.joblib"
FEATURE_LIST_FILE = MODELS_DIR / "feature_names.json"

# ---------------------------------------------------------------------------
# Database — Chapter 3, §3.5.1 and Table 3.4 (PostgreSQL v15)
# ---------------------------------------------------------------------------
# Loaded from .env. Format for Neon:
#   postgresql+psycopg://<user>:<password>@<host>/<db>?sslmode=require
import os
from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")
DATABASE_URL = os.getenv("DATABASE_URL", "")

# Table names used by the schema
TABLE_CUSTOMERS = "customers"             # original + engineered features
TABLE_PREDICTIONS = "predictions"         # churn probability, tier, timestamp
TABLE_SHAP_VALUES = "shap_values"         # per-customer feature contributions (JSONB)
TABLE_RECOMMENDATIONS = "recommendations" # generated retention actions
TABLE_MODEL_METADATA = "model_metadata"   # selected model, metrics, run timestamp

# ---------------------------------------------------------------------------
# Reproducibility — Chapter 3, §3.3.4
# ---------------------------------------------------------------------------
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Data schema — Chapter 3, Table 3.1 & Table 3.3
# ---------------------------------------------------------------------------
TARGET_COLUMN = "Exited"

ADMINISTRATIVE_COLUMNS = ["RowNumber", "CustomerId", "Surname"]

ONE_HOT_COLUMNS = ["Geography", "Gender"]                 # nominal
ORDINAL_COLUMNS = ["Age_Group", "Tenure_Group"]           # ordered

AGE_GROUP_ORDER = ["Young", "Middle", "Senior"]           # 18-30 / 31-50 / 51+
TENURE_GROUP_ORDER = ["New", "Developing", "Loyal"]       # 0-2 / 3-6 / 7-10

# Continuous features standardised via z-score (Equation 3.1).
# Binary flags (HasCrCard, IsActiveMember, Zero_Balance_Flag, High_Risk_Product_Flag)
# are NOT scaled — they are already on a 0/1 scale.
CONTINUOUS_COLUMNS = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
    "Balance_to_Salary_Ratio",
    "Products_per_Tenure_Year",
    "Engagement_Score",
]

# ---------------------------------------------------------------------------
# Train/test split — Chapter 3, §3.3.4
# ---------------------------------------------------------------------------
TEST_SIZE = 0.20      # 80/20 stratified split
STRATIFY = True

# ---------------------------------------------------------------------------
# Risk segmentation thresholds — Chapter 3, Algorithm 3.2, Step 6
# ---------------------------------------------------------------------------
HIGH_RISK_THRESHOLD = 0.70
MEDIUM_RISK_THRESHOLD = 0.40

RISK_TIERS = {
    "HIGH": "High Risk",
    "MEDIUM": "Medium Risk",
    "LOW": "Low Risk",
}

# ---------------------------------------------------------------------------
# Model-selection criterion — Chapter 3, Algorithm 3.2, Step 4
# ---------------------------------------------------------------------------
SELECTION_PRIMARY_METRIC = "auc_roc"
SELECTION_F1_FLOOR = 0.75      # best_model = argmax(AUC) subject to F1 >= 0.75

# ---------------------------------------------------------------------------
# Evaluation metrics reported for every model — Chapter 3, §3.4.2
# ---------------------------------------------------------------------------
EVAL_METRICS = ["accuracy", "precision", "recall", "f1", "auc_roc"]
