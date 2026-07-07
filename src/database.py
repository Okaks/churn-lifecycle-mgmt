"""
Database layer — Chapter 3, section 3.5.1 and Table 3.4.

Defines the SQLAlchemy engine (Neon PostgreSQL) and the Core Table objects
for the four pipeline-owned tables: predictions, shap_values,
recommendations, and model_metadata. The customers table is populated
directly from the engineered CSV via pandas.to_sql (scripts/load_data.py)
and is not defined here as a Core Table — it's read by column name only.

Includes connection-resilience settings (pool_pre_ping, pool_recycle) to
handle Neon's serverless autosuspend: idle computes go to sleep and the
first query after a sleep needs a fresh, validated connection rather than
a stale one from the pool.
"""
from __future__ import annotations

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
)
from sqlalchemy.dialects.postgresql import JSONB

from src.config import (
    DATABASE_URL,
    TABLE_MODEL_METADATA,
    TABLE_PREDICTIONS,
    TABLE_RECOMMENDATIONS,
    TABLE_SHAP_VALUES,
)

# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
# pool_pre_ping: issues a lightweight SELECT 1 before handing out a pooled
#   connection, so a connection that died while Neon's compute was
#   autosuspended gets silently replaced instead of raising mid-query.
# pool_recycle=280: recycles connections just under Neon's ~5 minute idle
#   timeout, so SQLAlchemy never hands out a connection old enough to have
#   been dropped server-side.
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=280,
)

metadata = MetaData()

# ---------------------------------------------------------------------------
# predictions — one row per customer, overwritten each inference run
# (src/inference.py: write_predictions)
# ---------------------------------------------------------------------------
predictions = Table(
    TABLE_PREDICTIONS,
    metadata,
    Column("customer_id", Integer, primary_key=True),
    Column("churn_probability", Float, nullable=False),
    Column("risk_tier", String, nullable=False),
    Column("model_version", String, nullable=False),
    Column("predicted_at", DateTime(timezone=True), nullable=False),
)

# ---------------------------------------------------------------------------
# shap_values — one row per customer, JSONB feature contributions
# (src/inference.py: write_shap_values)
# ---------------------------------------------------------------------------
shap_values = Table(
    TABLE_SHAP_VALUES,
    metadata,
    Column("customer_id", Integer, primary_key=True),
    Column("feature_contributions", JSONB, nullable=False),
    Column("base_value", Float, nullable=False),
    Column("computed_at", DateTime(timezone=True), nullable=False),
)

# ---------------------------------------------------------------------------
# recommendations — one row per customer, rule-based retention action
# (src/recommender.py: write_recommendations)
# ---------------------------------------------------------------------------
recommendations = Table(
    TABLE_RECOMMENDATIONS,
    metadata,
    Column("customer_id", Integer, primary_key=True),
    Column("risk_tier", String, nullable=False),
    Column("recommendation_type", String, nullable=False),
    Column("recommendation_text", String, nullable=False),
    Column("rationale", String, nullable=False),
    Column("generated_at", DateTime(timezone=True), nullable=False),
)

# ---------------------------------------------------------------------------
# model_metadata — one row per candidate model per training run
# (src/modeling.py: save_metrics_to_db). Rows accumulate across runs;
# filter by training_timestamp DESC for the latest.
# ---------------------------------------------------------------------------
model_metadata_table = Table(
    TABLE_MODEL_METADATA,
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("model_name", String, nullable=False),
    Column("accuracy", Float, nullable=False),
    Column("precision", Float, nullable=False),
    Column("recall", Float, nullable=False),
    Column("f1_score", Float, nullable=False),
    Column("auc_roc", Float, nullable=False),
    Column("hyperparameters", JSONB, nullable=False),
    Column("training_timestamp", DateTime(timezone=True), nullable=False),
    Column("is_selected", Boolean, nullable=False),
)


# ---------------------------------------------------------------------------
# Table creation
# ---------------------------------------------------------------------------
def create_all_tables() -> None:
    """Create predictions, shap_values, recommendations, model_metadata
    if they don't already exist. The customers table is created separately
    by pandas.to_sql in scripts/load_data.py, inferring types from the
    engineered CSV.
    """
    metadata.create_all(engine)
