"""
Customer Churn Prediction & Lifecycle Management Dashboard.

Implements the five-tab presentation layer specified in Chapter 3, section 3.5.4:

  1. Portfolio Overview       — aggregate metrics + tier distribution
  2. Customer Risk Explorer   — searchable per-customer table with details
  3. SHAP Explainability      — global feature importance + on-demand local
  4. Retention Recommendations — filterable list of retention actions
  5. Model Performance        — metrics comparison + confusion matrices + ROC

Reads live data from Neon Postgres (predictions, shap_values, recommendations,
model_metadata tables) and static figures from outputs/figures/.

Run standalone (venv active, cwd is project root):
    streamlit run dashboard/app.py
"""
from __future__ import annotations

# Make `src.*` imports work no matter how Streamlit is launched. Streamlit
# runs the script from dashboard/, so the project root isn't on sys.path
# by default. Adding it here keeps launch-command flexibility.
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import text

from src.config import (
    BEST_MODEL_FILE,
    FEATURE_LIST_FILE,
    FIGURES_DIR,
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    SCALER_FILE,
    TABLE_CUSTOMERS,
    TABLE_MODEL_METADATA,
    TABLE_PREDICTIONS,
    TABLE_RECOMMENDATIONS,
    TABLE_SHAP_VALUES,
)
from src.database import engine

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Small style tweaks for cleaner look
st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }

    /* Subtle border on plotly charts */
    .js-plotly-plot {
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 8px;
        padding: 8px;
        background: rgba(255, 255, 255, 0.015);
    }

    /* Subtle border on matplotlib PNG images */
    .stImage img {
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 8px;
        max-height: 420px;
        width: 100%;
        object-fit: contain;
    }

    /* Default st.metric cards (used in tabs other than Portfolio Overview) */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(148, 163, 184, 0.15);
        padding: 14px 16px;
        border-radius: 8px;
    }

    /* Multiselect chip: dark background + white text so tier names remain readable */
    span[data-baseweb="tag"] {
        background-color: #374151 !important;
        color: #F9FAFB !important;
        border: 1px solid #5FDFDC !important;
    }
    span[data-baseweb="tag"] span {
        color: #F9FAFB !important;
    }

    /* Multiselect dropdown popover: dark surface, not white */
    ul[data-baseweb="menu"], div[data-baseweb="popover"] {
        background-color: #1F2937 !important;
        color: #F9FAFB !important;
    }
    ul[data-baseweb="menu"] li {
        color: #F9FAFB !important;
    }
    ul[data-baseweb="menu"] li:hover {
        background-color: #374151 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Consistent tier colour palette across every chart in the dashboard
# ---------------------------------------------------------------------------
TIER_COLOURS = {
    "High Risk": "#EF4444",       # red — danger
    "Medium Risk": "#F59E0B",     # amber — caution
    "Low Risk": "#14B8A6",        # teal — safe
}


def tier_pill(tier: str) -> str:
    """Return a coloured HTML pill for a risk tier."""
    colour = TIER_COLOURS.get(tier, "#64748B")
    return (
        f'<span style="background:{colour}; color:white; '
        f'padding:2px 10px; border-radius:12px; font-size:12px; '
        f'font-weight:500;">{tier}</span>'
    )


def metric_card(label: str, value: str, value_colour: str, delta: str | None = None) -> str:
    """Custom HTML metric card with control over label + value + delta colours.

    Uses a fixed min-height so cards with and without a delta line render at
    identical heights across the Portfolio Overview row.
    """
    delta_html = ""
    if delta:
        delta_html = (
            f'<div style="color:{value_colour}; font-size:12px; '
            f'margin-top:6px; font-weight:500;">{delta}</div>'
        )
    else:
        # Invisible spacer keeps card heights identical when delta is absent.
        delta_html = (
            '<div style="font-size:12px; margin-top:6px; visibility:hidden;">·</div>'
        )
    return f"""
<div style="background: rgba(255, 255, 255, 0.02);
            border: 1px solid {value_colour}55;
            padding: 14px 16px;
            border-radius: 8px;
            min-height: 108px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;">
    <div>
        <div style="color:#94A3B8; font-size:13px; font-weight:400;">{label}</div>
        <div style="color:{value_colour}; font-size:28px; font-weight:500;
                    margin-top:6px; line-height:1.1;">{value}</div>
    </div>
    {delta_html}
</div>
"""


# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner="Loading customer predictions...")
def load_predictions() -> pd.DataFrame:
    query = f"""
        SELECT
            c."CustomerId", c."Surname", c."Geography", c."Gender",
            c."Age", c."Tenure", c."Balance", c."NumOfProducts",
            c."IsActiveMember", c."HasCrCard", c."CreditScore",
            c."EstimatedSalary", c."Engagement_Score",
            c."Balance_to_Salary_Ratio", c."Exited",
            p.churn_probability, p.risk_tier, p.model_version, p.predicted_at
        FROM "{TABLE_CUSTOMERS}" c
        JOIN "{TABLE_PREDICTIONS}" p ON p.customer_id = c."CustomerId"
    """
    return pd.read_sql(query, engine)


@st.cache_data(ttl=300, show_spinner="Loading recommendations...")
def load_recommendations() -> pd.DataFrame:
    query = f"""
        SELECT
            r.customer_id, c."Surname", r.risk_tier,
            r.recommendation_type, r.recommendation_text, r.rationale,
            r.generated_at
        FROM "{TABLE_RECOMMENDATIONS}" r
        JOIN "{TABLE_CUSTOMERS}" c ON c."CustomerId" = r.customer_id
    """
    return pd.read_sql(query, engine)


@st.cache_data(ttl=300, show_spinner="Loading model metadata...")
def load_model_metadata() -> pd.DataFrame:
    query = f"""
        SELECT DISTINCT ON (model_name)
            model_name, accuracy, precision, recall, f1_score, auc_roc,
            hyperparameters, training_timestamp, is_selected
        FROM "{TABLE_MODEL_METADATA}"
        ORDER BY model_name, training_timestamp DESC
    """
    df = pd.read_sql(query, engine)
    return df.sort_values("auc_roc", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=300)
def load_shap_for_customer(customer_id: int) -> dict | None:
    query = text(
        f'SELECT * FROM "{TABLE_SHAP_VALUES}" WHERE customer_id = :cid'
    )
    with engine.connect() as conn:
        row = conn.execute(query, {"cid": int(customer_id)}).mappings().first()
    return dict(row) if row else None


@st.cache_data
def load_shap_feature_importance() -> pd.DataFrame | None:
    path = Path("outputs/tables/shap_feature_importance.csv")
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(ttl=300, show_spinner="Loading customer explanations...")
def load_explanations_table() -> pd.DataFrame:
    """One query, one dataframe — customers + predictions + SHAP + recommendations."""
    query = f"""
        SELECT
            c."CustomerId", c."Surname", c."Age", c."Tenure",
            c."Balance", c."NumOfProducts", c."IsActiveMember",
            c."CreditScore", c."EstimatedSalary", c."Engagement_Score",
            c."Balance_to_Salary_Ratio", c."Products_per_Tenure_Year",
            c."Geography", c."Gender", c."Exited",
            p.churn_probability, p.risk_tier,
            s.feature_contributions,
            r.recommendation_type, r.recommendation_text, r.rationale
        FROM "{TABLE_CUSTOMERS}" c
        JOIN "{TABLE_PREDICTIONS}" p ON p.customer_id = c."CustomerId"
        LEFT JOIN "{TABLE_SHAP_VALUES}" s ON s.customer_id = c."CustomerId"
        LEFT JOIN "{TABLE_RECOMMENDATIONS}" r ON r.customer_id = c."CustomerId"
    """
    return pd.read_sql(query, engine)


# ---------------------------------------------------------------------------
# Plain-English explanation engine
# ---------------------------------------------------------------------------
# Gender and Geography are population-level attributes, not individually
# actionable, so they are excluded from per-customer explanations. Their
# aggregate patterns are surfaced in Portfolio Overview instead.
_EXCLUDED_PREFIXES = ("Gender_", "Geography_")


def explain_feature(feature: str, shap_value: float, row: dict) -> str | None:
    """Return plain-English narrative for one feature-contribution, or None to skip."""
    if any(feature.startswith(p) for p in _EXCLUDED_PREFIXES):
        return None
    is_risk = shap_value > 0

    if feature == "IsActiveMember":
        return (
            "Has been inactive on the platform recently"
            if is_risk
            else "Actively using the platform"
        )
    if feature == "Engagement_Score":
        return (
            "Low engagement with digital channels"
            if is_risk
            else "Strong engagement with the app"
        )
    if feature == "NumOfProducts":
        n = int(row.get("NumOfProducts", 1))
        if is_risk:
            if n == 1:
                return "Holds only one product with the bank"
            if n >= 3:
                return "Multi-product customer showing disengagement signals"
            return None
        if n == 2:
            return "Well-diversified product relationship"
        if n >= 3:
            return "Deep multi-product relationship"
        return None
    if feature == "Age":
        return (
            "In age band with historically higher attrition"
            if is_risk
            else "In age band with strong retention patterns"
        )
    if feature == "Tenure":
        return (
            "Newer customer, still in trial period"
            if is_risk
            else "Long-tenured, established relationship"
        )
    if feature == "Balance":
        return (
            "Large balance holder — may be shopping rates"
            if is_risk
            else "Steady balance profile"
        )
    if feature == "CreditScore":
        return (
            "Below-average credit score"
            if is_risk
            else "Strong credit profile"
        )
    if feature == "Balance_to_Salary_Ratio":
        return "Balance disproportionate to income" if is_risk else None
    if feature == "Products_per_Tenure_Year":
        return "Rapid product acquisition — possible over-selling" if is_risk else None
    # EstimatedSalary, HasCrCard, Age_Group, Tenure_Group, Zero_Balance_Flag,
    # High_Risk_Product_Flag — not translated (either not actionable or
    # already covered by their continuous cousin)
    return None


def build_customer_explanation(row: pd.Series) -> tuple[list[str], list[str]]:
    """Return (risk_factors, protective_factors) as short lists of plain-English clauses."""
    contribs = row.get("feature_contributions")
    if not isinstance(contribs, dict):
        return [], []
    row_dict = row.to_dict()
    ranked = sorted(contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)
    risk, protective = [], []
    for feat, val in ranked:
        text = explain_feature(feat, val, row_dict)
        if text is None:
            continue
        if val > 0 and len(risk) < 3:
            risk.append(text)
        elif val < 0 and len(protective) < 2:
            protective.append(text)
        if len(risk) >= 3 and len(protective) >= 2:
            break
    return risk, protective


def format_risk_narrative(risk_factors: list[str]) -> str:
    """Turn the risk-factor list into a single readable string."""
    if not risk_factors:
        return "No specific risk drivers stood out — but overall pattern still elevates churn probability."
    return " · ".join(risk_factors)


def format_protective_narrative(
    protective_factors: list[str], num_products: int, is_active: int
) -> str:
    """Turn protective factors into a readable string, with a clear message when empty."""
    if protective_factors:
        return " · ".join(protective_factors)
    # No protective factors — describe what's missing and hint at intervention type.
    hint_parts = []
    if is_active == 0:
        hint_parts.append("not currently active")
    if num_products <= 1:
        hint_parts.append("shallow product relationship")
    if hint_parts:
        return (
            "No strong protective factors — "
            + ", ".join(hint_parts)
            + ". Priority for retention outreach."
        )
    return "No strong protective factors identified — minimal buffer against churn."


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("Churn Framework")
st.sidebar.markdown(
    "**A Framework for Customer Churn Prediction and Lifecycle Management "
    "to Curtail Customer Attrition in Nigerian Digital Banks**"
)
st.sidebar.markdown("---")
st.sidebar.markdown("**How risk tiers are assigned**")
st.sidebar.caption(
    f"Every customer's churn probability is scored from 0 to 1. "
    f"Customers scoring **{HIGH_RISK_THRESHOLD} or above** are classified "
    f"**High Risk**, from **{MEDIUM_RISK_THRESHOLD} to {HIGH_RISK_THRESHOLD - 0.01:.2f}** "
    f"**Medium Risk**, and below **{MEDIUM_RISK_THRESHOLD}** **Low Risk**."
)
st.sidebar.markdown("---")
st.sidebar.caption("Data layer: Neon PostgreSQL 18")

# ---------------------------------------------------------------------------
# Load core data
# ---------------------------------------------------------------------------
predictions_df = load_predictions()
recommendations_df = load_recommendations()
model_metadata_df = load_model_metadata()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_explorer, tab_shap, tab_reco, tab_perf = st.tabs([
    "📈 Portfolio Overview",
    "👤 Customer Risk Explorer",
    "🔍 Customer Explainability",
    "💡 Retention Recommendations",
    "🎯 Model Performance",
])


# ===========================================================================
# TAB 1 — Portfolio Overview
# ===========================================================================
with tab_overview:
    st.header("Portfolio Overview")
    st.caption(
        "Aggregate churn risk metrics across the entire customer base."
    )

    total = len(predictions_df)
    high = (predictions_df["risk_tier"] == "High Risk").sum()
    medium = (predictions_df["risk_tier"] == "Medium Risk").sum()
    low = (predictions_df["risk_tier"] == "Low Risk").sum()
    avg_prob = predictions_df["churn_probability"].mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(
        metric_card("Total Customers", f"{total:,}", "#94A3B8"),
        unsafe_allow_html=True,
    )
    c2.markdown(
        metric_card(
            "High Risk", f"{high:,}",
            TIER_COLOURS["High Risk"],
            f"{high/total*100:.1f}% of portfolio",
        ),
        unsafe_allow_html=True,
    )
    c3.markdown(
        metric_card(
            "Medium Risk", f"{medium:,}",
            TIER_COLOURS["Medium Risk"],
            f"{medium/total*100:.1f}% of portfolio",
        ),
        unsafe_allow_html=True,
    )
    c4.markdown(
        metric_card(
            "Low Risk", f"{low:,}",
            TIER_COLOURS["Low Risk"],
            f"{low/total*100:.1f}% of portfolio",
        ),
        unsafe_allow_html=True,
    )
    c5.markdown(
        metric_card("Avg P(churn)", f"{avg_prob:.3f}", "#5FDFDC"),
        unsafe_allow_html=True,
    )

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Risk Tier Distribution")
        tier_counts = (
            predictions_df["risk_tier"]
            .value_counts()
            .reindex(["High Risk", "Medium Risk", "Low Risk"])
        )
        fig = px.pie(
            values=tier_counts.values,
            names=tier_counts.index,
            color=tier_counts.index,
            color_discrete_map=TIER_COLOURS,
            hole=0.4,
        )
        fig.update_layout(showlegend=True, height=400)
        st.plotly_chart(fig, width='stretch')

    with col_right:
        st.subheader("Churn Probability Distribution")
        fig = px.histogram(
            predictions_df,
            x="churn_probability",
            nbins=40,
            color="risk_tier",
            color_discrete_map=TIER_COLOURS,
        )
        fig.add_vline(
            x=HIGH_RISK_THRESHOLD, line_dash="dash", line_color="white",
            annotation_text=f"High threshold {HIGH_RISK_THRESHOLD}",
        )
        fig.add_vline(
            x=MEDIUM_RISK_THRESHOLD, line_dash="dash", line_color="white",
            annotation_text=f"Medium threshold {MEDIUM_RISK_THRESHOLD}",
        )
        fig.update_layout(height=400, xaxis_title="P(churn)", yaxis_title="Customers")
        st.plotly_chart(fig, width='stretch')

    st.markdown("---")
    with st.expander("Deeper cuts — risk by geography, gender, and population patterns", expanded=False):
        st.caption(
            "Segment-level breakdowns for portfolio strategy planning. "
            "Population-level patterns describe the customer base — they inform strategy, not individual customer treatment."
        )

        st.markdown("**Predicted risk tiers by segment**")
        col_geo, col_gender = st.columns(2)
        with col_geo:
            geo_tier = (
                predictions_df.groupby(["Geography", "risk_tier"])
                .size().reset_index(name="count")
            )
            fig = px.bar(
                geo_tier, x="Geography", y="count", color="risk_tier",
                color_discrete_map=TIER_COLOURS,
                barmode="group",
            )
            fig.update_layout(height=320)
            st.plotly_chart(fig, width='stretch')
        with col_gender:
            gen_tier = (
                predictions_df.groupby(["Gender", "risk_tier"])
                .size().reset_index(name="count")
            )
            fig = px.bar(
                gen_tier, x="Gender", y="count", color="risk_tier",
                color_discrete_map=TIER_COLOURS,
                barmode="group",
            )
            fig.update_layout(height=320)
            st.plotly_chart(fig, width='stretch')

        st.markdown("---")
        st.markdown("**Actual observed churn rate by segment**")
        pat_gen, pat_geo = st.columns(2)
        with pat_gen:
            gender_stats = (
                predictions_df.groupby("Gender")["Exited"]
                .agg(rate="mean", total="count")
                .reset_index()
            )
            gender_stats["Churn rate (%)"] = (gender_stats["rate"] * 100).round(1)
            fig = px.bar(
                gender_stats, x="Gender", y="Churn rate (%)",
                text="Churn rate (%)",
                color="Gender",
                color_discrete_sequence=["#5FDFDC", "#94A3B8"],
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(height=380, showlegend=False, margin=dict(t=40, b=40))
            st.plotly_chart(fig, width='stretch')

        with pat_geo:
            geo_stats = (
                predictions_df.groupby("Geography")["Exited"]
                .agg(rate="mean", total="count")
                .reset_index()
            )
            geo_stats["Churn rate (%)"] = (geo_stats["rate"] * 100).round(1)
            geo_stats = geo_stats.sort_values("Churn rate (%)", ascending=False)
            fig = px.bar(
                geo_stats, x="Geography", y="Churn rate (%)",
                text="Churn rate (%)",
                color="Geography",
                color_discrete_sequence=["#5FDFDC", "#38BDF8", "#818CF8"],
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(height=380, showlegend=False, margin=dict(t=40, b=40))
            st.plotly_chart(fig, width='stretch')


# ===========================================================================
# TAB 2 — Customer Risk Explorer
# ===========================================================================
with tab_explorer:
    st.header("Customer Risk Explorer")
    st.caption(
        "Search, filter, and drill into individual customer risk profiles."
    )

    fc1, fc2, fc3, fc4 = st.columns([1, 1, 1, 1])
    with fc1:
        tier_filter = st.multiselect(
            "Risk Tier",
            options=["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk"],
        )
    with fc2:
        geo_filter = st.multiselect(
            "Geography",
            options=sorted(predictions_df["Geography"].unique()),
            default=[],
        )
    with fc3:
        active_filter = st.selectbox(
            "Active Member",
            options=["All", "Active", "Inactive"],
        )
    with fc4:
        min_prob = st.slider("Show only customers with churn probability at least", 0.0, 1.0, 0.0, 0.05)

    filtered = predictions_df.copy()
    if tier_filter:
        filtered = filtered[filtered["risk_tier"].isin(tier_filter)]
    if geo_filter:
        filtered = filtered[filtered["Geography"].isin(geo_filter)]
    if active_filter == "Active":
        filtered = filtered[filtered["IsActiveMember"] == 1]
    elif active_filter == "Inactive":
        filtered = filtered[filtered["IsActiveMember"] == 0]
    filtered = filtered[filtered["churn_probability"] >= min_prob]

    filtered = filtered.sort_values("churn_probability", ascending=False)
    st.markdown(f"**Showing {len(filtered):,} of {len(predictions_df):,} customers**")

    # Coloured tier indicator prepended so High Risk visually reads as red.
    _TIER_EMOJI = {"High Risk": "🔴", "Medium Risk": "🟠", "Low Risk": "🟢"}
    display_filtered = filtered.copy()
    display_filtered["Tier"] = display_filtered["risk_tier"].map(
        lambda t: f"{_TIER_EMOJI.get(t, '⚪')} {t}"
    )

    show_cols = [
        "CustomerId", "Surname", "Geography", "Gender", "Age",
        "NumOfProducts", "IsActiveMember", "Balance",
        "churn_probability", "Tier",
    ]
    st.dataframe(
        display_filtered[show_cols].head(200),
        width='stretch',
        hide_index=True,
        column_config={
            "churn_probability": st.column_config.NumberColumn(
                "P(churn)", format="%.3f",
            ),
        },
    )
    if len(filtered) > 200:
        st.caption(f"Showing first 200 rows. Refine filters to see more specific results.")

    st.markdown("---")
    st.subheader("Customer Deep Dive")
    if len(filtered):
        cid_options = filtered["CustomerId"].tolist()[:200]
        selected_cid = st.selectbox(
            "Select CustomerId for detail view",
            options=cid_options,
        )
        row = filtered[filtered["CustomerId"] == selected_cid].iloc[0]

        dc1, dc2, dc3, dc4 = st.columns(4)
        dc1.metric("Risk Tier", row["risk_tier"])
        dc2.metric("P(churn)", f"{row['churn_probability']:.4f}")
        dc3.metric("Actual (Exited)", "Yes" if row["Exited"] == 1 else "No")
        dc4.metric("Active", "Yes" if row["IsActiveMember"] == 1 else "No")

        detail_cols = st.columns(2)
        with detail_cols[0]:
            st.markdown("**Demographics**")
            st.write(
                f"- Surname: {row['Surname']}\n"
                f"- Age: {row['Age']}\n"
                f"- Gender: {row['Gender']}\n"
                f"- Geography: {row['Geography']}\n"
                f"- Credit Score: {int(row['CreditScore'])}"
            )
        with detail_cols[1]:
            st.markdown("**Banking Profile**")
            st.write(
                f"- Products: {int(row['NumOfProducts'])}\n"
                f"- Tenure: {int(row['Tenure'])} years\n"
                f"- Balance: {row['Balance']:,.2f}\n"
                f"- Salary: {row['EstimatedSalary']:,.2f}\n"
                f"- Engagement Score: {row['Engagement_Score']:.2f}"
            )

        rec_row = recommendations_df[recommendations_df["customer_id"] == selected_cid]
        if len(rec_row):
            r = rec_row.iloc[0]
            st.markdown(f"**Recommendation:** `{r['recommendation_type']}`")
            st.info(r["recommendation_text"])
            st.caption(f"Rationale: {r['rationale']}")
    else:
        st.info("No customers match the current filters.")


# ===========================================================================
# TAB 3 — Customer Explainability (table-first, plain English)
# ===========================================================================
with tab_shap:
    st.header("Customer Explainability")
    st.caption(
        "What's driving each customer's churn risk — in plain English, without technical jargon. "
        "Individual explanations focus on behavioural and contextual factors that a retention team can act on. "
        "Structural population-level patterns (gender, location) appear in Portfolio Overview instead."
    )

    explanations_df = load_explanations_table()

    # ---- Filters ----
    sf1, sf2, sf3 = st.columns([1, 1, 1])
    with sf1:
        exp_tier = st.multiselect(
            "Risk Tier",
            options=["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk"],
            key="exp_tier",
        )
    with sf2:
        exp_min_prob = st.slider(
            "Show only customers with churn probability at least", 0.0, 1.0, 0.0, 0.05, key="exp_min_prob"
        )
    with sf3:
        exp_search = st.number_input(
            "Search by CustomerId (0 = ignore)",
            min_value=0,
            value=0,
            step=1,
            key="exp_search",
        )

    filtered_exp = explanations_df.copy()
    if exp_tier:
        filtered_exp = filtered_exp[filtered_exp["risk_tier"].isin(exp_tier)]
    filtered_exp = filtered_exp[filtered_exp["churn_probability"] >= exp_min_prob]
    if exp_search > 0:
        filtered_exp = filtered_exp[filtered_exp["CustomerId"] == exp_search]

    filtered_exp = filtered_exp.sort_values(
        "churn_probability", ascending=False
    ).reset_index(drop=True)

    # Build plain-English explanations for the visible rows only (top 200)
    with st.spinner("Building plain-English explanations..."):
        display_rows = filtered_exp.head(200).copy()
        risk_factors_list, protective_list = [], []
        for _, row in display_rows.iterrows():
            r, p = build_customer_explanation(row)
            risk_factors_list.append(format_risk_narrative(r))
            protective_list.append(
                format_protective_narrative(
                    p,
                    int(row.get("NumOfProducts", 0)),
                    int(row.get("IsActiveMember", 0)),
                )
            )
        display_rows["Why at risk"] = risk_factors_list
        display_rows["What's protecting them"] = protective_list

    st.markdown(
        f"**Showing {min(len(filtered_exp), 200):,} of {len(explanations_df):,} customers** "
        f"(top 200 by churn probability shown; refine filters to narrow further)"
    )

    # Coloured tier indicator so High Risk visually reads as red.
    _TIER_EMOJI_EXP = {"High Risk": "🔴", "Medium Risk": "🟠", "Low Risk": "🟢"}
    display_rows["Tier"] = display_rows["risk_tier"].map(
        lambda t: f"{_TIER_EMOJI_EXP.get(t, '⚪')} {t}"
    )

    show_cols = [
        "CustomerId", "Surname", "churn_probability", "Tier",
        "Why at risk", "What's protecting them", "recommendation_type",
    ]
    st.dataframe(
        display_rows[show_cols],
        width='stretch',
        hide_index=True,
        column_config={
            "CustomerId": st.column_config.NumberColumn("Customer ID", format="%d"),
            "Surname": "Name",
            "churn_probability": st.column_config.NumberColumn(
                "P(churn)", format="%.3f",
            ),
            "Why at risk": st.column_config.TextColumn("Why at risk", width="large"),
            "What's protecting them": st.column_config.TextColumn(
                "What's protecting them", width="medium"
            ),
            "recommendation_type": st.column_config.TextColumn(
                "Recommended action", width="medium"
            ),
        },
    )

    # ---- Customer Detail ----
    st.markdown("---")
    st.subheader("Customer Detail")

    if len(display_rows):
        selected_cid = st.selectbox(
            "Select a CustomerId for the full explanation",
            options=display_rows["CustomerId"].tolist(),
            key="exp_selected_cid",
        )
        detail = display_rows[display_rows["CustomerId"] == selected_cid].iloc[0]

        dc1, dc2, dc3 = st.columns([1, 1, 2])
        with dc1:
            st.markdown(f"**{detail['Surname']}**")
            st.caption(f"CustomerId: {int(detail['CustomerId'])}")
            st.metric("Risk Tier", detail["risk_tier"])
            st.metric("Churn Probability", f"{detail['churn_probability']:.3f}")
            st.metric("Actual (Exited)", "Yes" if detail["Exited"] == 1 else "No")

        with dc2:
            st.markdown("**Why this customer is flagged**")
            risk_text = detail["Why at risk"]
            if "No specific risk drivers" in risk_text:
                st.caption(risk_text)
            else:
                for factor in risk_text.split(" · "):
                    st.markdown(f"⚠️ {factor}")

            st.markdown("**What's protecting them**")
            prot_text = detail["What's protecting them"]
            if "No strong protective factors" in prot_text:
                st.caption(prot_text)
            else:
                for factor in prot_text.split(" · "):
                    st.markdown(f"✅ {factor}")

        with dc3:
            st.markdown("**Recommended action**")
            st.markdown(f"`{detail['recommendation_type']}`")
            if pd.notna(detail.get("recommendation_text")):
                st.info(detail["recommendation_text"])
            if pd.notna(detail.get("rationale")):
                st.caption(f"Rationale: {detail['rationale']}")

        # Technical SHAP breakdown — hidden by default
        with st.expander("Technical SHAP breakdown (for analysts)", expanded=False):
            st.caption(
                "Raw feature contributions in log-odds space, sorted by absolute impact. "
                "Positive values push predicted churn probability up; negative values pull it down."
            )
            contribs = detail.get("feature_contributions") or {}
            if contribs:
                contrib_df = pd.DataFrame([
                    {"feature": k, "shap_value": v} for k, v in contribs.items()
                ])
                contrib_df["abs_value"] = contrib_df["shap_value"].abs()
                contrib_df = contrib_df.sort_values("abs_value", ascending=True).tail(15)
                contrib_df["direction"] = contrib_df["shap_value"].apply(
                    lambda x: "Increases churn risk" if x > 0 else "Decreases churn risk"
                )
                fig = px.bar(
                    contrib_df, x="shap_value", y="feature",
                    orientation="h", color="direction",
                    color_discrete_map={
                        "Increases churn risk": "#e63946",
                        "Decreases churn risk": "#1E3A8A",
                    },
                )
                fig.update_layout(
                    height=500,
                    xaxis_title="SHAP value (log-odds)",
                )
                st.plotly_chart(fig, width='stretch')
    else:
        st.info("No customers match the current filters.")

    # ---- Aggregate charts at the bottom ----
    st.markdown("---")
    with st.expander("Aggregate feature importance (all customers)", expanded=False):
        st.caption(
            "How each feature affects predictions across the entire customer base. "
            "For portfolio strategy and model diagnostics."
        )
        global_bar = FIGURES_DIR / "shap_global_bar.png"
        global_bee = FIGURES_DIR / "shap_global_summary.png"
        sc1, sc2 = st.columns(2)
        with sc1:
            if global_bar.exists():
                st.image(str(global_bar), caption="Mean absolute SHAP per feature")
            else:
                st.warning("Run `python -m src.explainability` first.")
        with sc2:
            if global_bee.exists():
                st.image(str(global_bee), caption="Beeswarm: feature contribution distribution")
            else:
                st.warning("Global beeswarm plot not found.")

        fi = load_shap_feature_importance()
        if fi is not None:
            st.dataframe(fi, width='stretch', hide_index=True)


# ===========================================================================
# TAB 4 — Retention Recommendations
# ===========================================================================
with tab_reco:
    st.header("Retention Recommendations")
    st.caption(
        "Actionable retention interventions generated per customer."
    )

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        rec_tier = st.multiselect(
            "Filter by tier",
            options=["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk"],
            key="rec_tier",
        )
    with rc2:
        rec_types = st.multiselect(
            "Filter by recommendation type",
            options=sorted(recommendations_df["recommendation_type"].unique()),
            default=[],
        )
    with rc3:
        search_id = st.number_input(
            "CustomerId (0 = ignore)",
            min_value=0,
            max_value=int(recommendations_df["customer_id"].max()),
            value=0,
        )

    filtered_rec = recommendations_df.copy()
    if rec_tier:
        filtered_rec = filtered_rec[filtered_rec["risk_tier"].isin(rec_tier)]
    if rec_types:
        filtered_rec = filtered_rec[filtered_rec["recommendation_type"].isin(rec_types)]
    if search_id > 0:
        filtered_rec = filtered_rec[filtered_rec["customer_id"] == search_id]

    st.markdown(f"**Showing {len(filtered_rec):,} of {len(recommendations_df):,} recommendations**")

    st.subheader("Recommendation Mix")
    mix = (
        filtered_rec.groupby(["risk_tier", "recommendation_type"])
        .size().reset_index(name="count")
    )
    # Sort so the largest bars sit at the top of the horizontal chart
    mix = mix.sort_values("count", ascending=True)

    # Hide legend when only one tier is selected — becomes redundant noise
    show_legend = mix["risk_tier"].nunique() > 1

    fig = px.bar(
        mix,
        x="count",
        y="recommendation_type",
        color="risk_tier",
        color_discrete_map=TIER_COLOURS,
        orientation="h",
        text="count",
        labels={
            "recommendation_type": "",
            "count": "Number of customers",
            "risk_tier": "Risk tier",
        },
    )
    fig.update_traces(textposition="outside", textfont_size=12)
    fig.update_layout(
        height=max(320, 45 * len(mix) + 80),
        showlegend=show_legend,
        margin=dict(t=30, b=40, l=10, r=60),
    )
    st.plotly_chart(fig, width='stretch')

    st.subheader("Recommendation List")
    st.dataframe(
        filtered_rec[[
            "customer_id", "Surname", "risk_tier",
            "recommendation_type", "recommendation_text",
        ]].head(500),
        width='stretch',
    )
    if len(filtered_rec) > 500:
        st.caption("Showing first 500 rows. Refine filters to see specific segments.")


# ===========================================================================
# TAB 5 — Model Performance
# ===========================================================================
with tab_perf:
    st.header("Model Performance")
    st.caption(
        "Evaluation results across all candidate models on the held-out test set."
    )

    st.subheader("Metrics Comparison")
    display_df = model_metadata_df.copy()
    display_df["Selected"] = display_df["is_selected"].map({True: "✅", False: ""})
    metric_cols = ["accuracy", "precision", "recall", "f1_score", "auc_roc"]
    for c in metric_cols:
        display_df[c] = display_df[c].apply(lambda v: f"{v:.4f}")
    st.dataframe(
        display_df[[
            "model_name", "accuracy", "precision", "recall",
            "f1_score", "auc_roc", "Selected",
        ]],
        width='stretch',
        hide_index=True,
    )

    st.markdown("---")

    fig_dir = FIGURES_DIR
    metric_fig = fig_dir / "metric_comparison.png"
    roc_fig = fig_dir / "roc_curves.png"

    mc1, mc2 = st.columns(2)
    with mc1:
        st.subheader("Metric Comparison Chart")
        if metric_fig.exists():
            st.image(str(metric_fig))
        else:
            st.warning("Run `python -m src.evaluation` to generate this figure.")
    with mc2:
        st.subheader("ROC Curves")
        if roc_fig.exists():
            st.image(str(roc_fig))
        else:
            st.warning("Run `python -m src.evaluation` to generate this figure.")

    st.markdown("---")
    st.subheader("Confusion Matrices")
    cm_files = {
        "Logistic Regression": fig_dir / "confusion_matrix_logistic_regression.png",
        "Random Forest": fig_dir / "confusion_matrix_random_forest.png",
        "XGBoost": fig_dir / "confusion_matrix_xgboost.png",
        "LightGBM": fig_dir / "confusion_matrix_lightgbm.png",
    }
    cm_cols = st.columns(2)
    for i, (name, path) in enumerate(cm_files.items()):
        with cm_cols[i % 2]:
            st.markdown(f"**{name}**")
            if path.exists():
                st.image(str(path))
            else:
                st.warning(f"Missing: {path.name}")

    st.markdown("---")
    st.subheader("Best Hyperparameters")
    for _, row in model_metadata_df.iterrows():
        selected_flag = " ✅ SELECTED" if row["is_selected"] else ""
        st.markdown(f"**{row['model_name']}{selected_flag}**")
        st.json(row["hyperparameters"])
