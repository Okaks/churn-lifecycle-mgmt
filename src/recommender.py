"""
Retention Recommendation Rule Engine.

Implements the per-customer retention recommendation step specified in
Chapter 3, Algorithm 3.2 step 7. The rule engine reads four inputs per customer
- {risk_tier, engagement_band, IsActiveMember, NumOfProducts} - and produces
one recommendation.

Rules are designed for Nigerian digital-first banks (Opay, Kuda, PalmPay,
Moniepoint, Sterling, Carbon, etc.) rather than traditional branch banking:
interventions route through in-app messaging, USSD codes, airtime rewards,
cashback, fee waivers, and referral programs.

Engagement bands are percentile-based on Engagement_Score across the entire
customer set:
    LOW    = bottom 25%
    HIGH   = top 25%
    MEDIUM = middle 50%

Priority-based rule matching: first matching rule per tier wins.

Run standalone (after inference has been executed):
    python -m src.recommender
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sqlalchemy import insert, text

from src.config import (
    RISK_TIERS,
    TABLE_CUSTOMERS,
    TABLE_PREDICTIONS,
    TABLE_RECOMMENDATIONS,
)
from src.database import engine, recommendations as recommendations_table


# ---------------------------------------------------------------------------
# Engagement bands (percentile-based over the whole customer set)
# ---------------------------------------------------------------------------
def compute_engagement_bands(scores: pd.Series) -> tuple[float, float]:
    """Return (low_cut, high_cut) — the 25th and 75th percentiles."""
    return float(scores.quantile(0.25)), float(scores.quantile(0.75))


def band_of(score: float, low_cut: float, high_cut: float) -> str:
    if score <= low_cut:
        return "LOW"
    if score >= high_cut:
        return "HIGH"
    return "MEDIUM"


# ---------------------------------------------------------------------------
# Recommendation catalogue
# ---------------------------------------------------------------------------
# Each entry: (recommendation_type, customer_facing_text, rationale)

REC_HIGH_VALUE_OUTREACH = (
    "HIGH_VALUE_OUTREACH",
    "As one of our most valued customers, we'd like to personally review your "
    "account and offer benefits tailored to you. Expect a call from our "
    "Priority Care team within 48 hours.",
    "High-risk customer with 3+ products represents significant share of "
    "wallet; personalised human contact preserves the multi-product "
    "relationship.",
)

REC_USSD_REENGAGE = (
    "USSD_REENGAGE",
    "We miss you. Dial *966*456# from your registered mobile number this week "
    "to claim N500 free airtime credit on your first transaction.",
    "Inactive customer with low engagement is a dormancy risk; USSD works on "
    "any phone and airtime is a universally valued reward.",
)

REC_PRODUCT_DIVERSIFY = (
    "PRODUCT_DIVERSIFY",
    "Open our high-yield Savings account with zero maintenance fees for the "
    "next 6 months. Get started in under 2 minutes in the app.",
    "Single-product holders churn more; deepening the relationship "
    "strengthens retention.",
)

REC_PRIORITY_OUTREACH = (
    "PRIORITY_OUTREACH",
    "A senior retention specialist will reach out via in-app chat within 48 "
    "hours with a personalised offer.",
    "High-risk fallback — direct human contact for customers not covered by "
    "the more specific rules.",
)

REC_ACTIVITY_CASHBACK = (
    "ACTIVITY_CASHBACK",
    "Complete any 3 transactions this month and earn 1% cashback on your "
    "next N10,000 of bill payments and airtime purchases.",
    "Inactive medium-risk customer needs a reason to transact; cashback ties "
    "the reward to the exact behaviour we want to reinforce.",
)

REC_FEE_WAIVER = (
    "FEE_WAIVER",
    "Enjoy zero transfer fees and free ATM withdrawals for the next 30 days, "
    "on us.",
    "Fee sensitivity is a leading disengagement driver in Nigerian digital "
    "banking; a temporary waiver removes friction and demonstrates value.",
)

REC_LITERACY_NUDGE = (
    "LITERACY_NUDGE",
    "New to investing? Our 5-minute in-app guide shows you how to start with "
    "as little as N1,000, and there are zero opening fees this month.",
    "Single-product medium-risk customers respond well to educational content "
    "paired with a low-friction next step.",
)

REC_PRIORITY_SUPPORT = (
    "PRIORITY_SUPPORT",
    "You've been upgraded to Priority Support: dedicated support line, "
    "reduced wait times, and faster dispute resolution.",
    "Medium-risk fallback — service quality improvements retain customers "
    "not motivated by cash-based rewards.",
)

REC_REFERRAL_INVITE = (
    "REFERRAL_INVITE",
    "Refer a friend and you both earn N2,500 when they complete their first "
    "transaction. Share your referral code from the app in one tap.",
    "Engaged multi-product customers are the ideal advocacy segment; referral "
    "rewards deepen loyalty and grow acquisition simultaneously.",
)

REC_SAVINGS_AUTO_ENROLL = (
    "SAVINGS_AUTO_ENROLL",
    "Set a savings goal in 60 seconds and we'll auto-save a small amount from "
    "every transaction. Reach your goal faster with our 12% p.a. rate.",
    "Active, engaged low-risk customers benefit from a nudge toward "
    "goal-based savings, which increases stickiness without asking them to "
    "change their transacting behaviour.",
)

REC_LOYALTY_REWARDS = (
    "LOYALTY_REWARDS",
    "Enjoy 1% cashback on all bill payments and airtime purchases this "
    "month, plus N200 free airtime every time you pay your electricity bill.",
    "Low-risk fallback — a steady stream of small rewards on habitual "
    "transactions maintains satisfaction without heavy operational cost.",
)


# ---------------------------------------------------------------------------
# Rule matching
# ---------------------------------------------------------------------------
def match_recommendation(
    risk_tier: str,
    engagement_band: str,
    is_active_member: int,
    num_of_products: int,
) -> tuple[str, str, str]:
    """Return (type, message, rationale) for a customer's inputs."""

    if risk_tier == RISK_TIERS["HIGH"]:
        if num_of_products >= 3:
            return REC_HIGH_VALUE_OUTREACH
        if is_active_member == 0 and engagement_band == "LOW":
            return REC_USSD_REENGAGE
        if num_of_products == 1:
            return REC_PRODUCT_DIVERSIFY
        return REC_PRIORITY_OUTREACH

    if risk_tier == RISK_TIERS["MEDIUM"]:
        if is_active_member == 0:
            return REC_ACTIVITY_CASHBACK
        if engagement_band == "LOW":
            return REC_FEE_WAIVER
        if num_of_products == 1:
            return REC_LITERACY_NUDGE
        return REC_PRIORITY_SUPPORT

    # LOW RISK
    if engagement_band == "HIGH" and num_of_products >= 2:
        return REC_REFERRAL_INVITE
    if is_active_member == 1 and engagement_band == "HIGH":
        return REC_SAVINGS_AUTO_ENROLL
    return REC_LOYALTY_REWARDS


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_customers_with_predictions() -> pd.DataFrame:
    """Join customers to their latest prediction row."""
    query = f"""
        SELECT
            c."CustomerId",
            c."IsActiveMember",
            c."NumOfProducts",
            c."Engagement_Score",
            p.risk_tier
        FROM "{TABLE_CUSTOMERS}" c
        JOIN "{TABLE_PREDICTIONS}" p ON p.customer_id = c."CustomerId"
    """
    df = pd.read_sql(query, engine)
    print(f"Loaded {len(df):,} customers with predictions.")
    return df


# ---------------------------------------------------------------------------
# Write recommendations
# ---------------------------------------------------------------------------
def write_recommendations(rows: list[dict]) -> None:
    """Truncate and repopulate the recommendations table."""
    with engine.begin() as conn:
        conn.execute(
            text(f'TRUNCATE "{TABLE_RECOMMENDATIONS}" RESTART IDENTITY')
        )
        for start in range(0, len(rows), 1000):
            conn.execute(
                insert(recommendations_table), rows[start : start + 1000]
            )
    print(f"Wrote {len(rows):,} rows to '{TABLE_RECOMMENDATIONS}'.")


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_summary(df: pd.DataFrame) -> None:
    print("\nRecommendation distribution:")
    print(f"  {'Tier':<12} {'Type':<25} {'Count':>7}  {'Share':>7}")
    print("  " + "-" * 55)
    total = len(df)
    for tier in [RISK_TIERS["HIGH"], RISK_TIERS["MEDIUM"], RISK_TIERS["LOW"]]:
        subset = df[df["risk_tier"] == tier]
        counts = subset["recommendation_type"].value_counts()
        for rec_type, count in counts.items():
            share = count / total * 100
            print(
                f"  {tier:<12} {rec_type:<25} {count:>7,}  {share:>6.2f}%"
            )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def run() -> None:
    print("=" * 78)
    print("Retention Recommendation Rule Engine")
    print("=" * 78)

    df = load_customers_with_predictions()

    print("\nComputing engagement bands (percentile-based)...")
    low_cut, high_cut = compute_engagement_bands(df["Engagement_Score"])
    print(
        f"  LOW    = Engagement_Score <= {low_cut:.2f} (bottom 25%)\n"
        f"  MEDIUM = {low_cut:.2f} < Engagement_Score < {high_cut:.2f}\n"
        f"  HIGH   = Engagement_Score >= {high_cut:.2f} (top 25%)"
    )

    print("\nApplying rules to every customer...")
    timestamp = datetime.now(timezone.utc)
    rows = []
    df_summary = []
    for _, r in df.iterrows():
        band = band_of(r["Engagement_Score"], low_cut, high_cut)
        rec_type, message, rationale = match_recommendation(
            r["risk_tier"],
            band,
            int(r["IsActiveMember"]),
            int(r["NumOfProducts"]),
        )
        rows.append({
            "customer_id": int(r["CustomerId"]),
            "risk_tier": r["risk_tier"],
            "recommendation_type": rec_type,
            "recommendation_text": message,
            "rationale": rationale,
            "generated_at": timestamp,
        })
        df_summary.append({
            "risk_tier": r["risk_tier"],
            "recommendation_type": rec_type,
        })

    print(f"Generated {len(rows):,} recommendations.")

    print("\nWriting to Neon Postgres...")
    write_recommendations(rows)

    print_summary(pd.DataFrame(df_summary))

    print("\n" + "=" * 78)
    print("Recommendation generation complete.")
    print("=" * 78)


if __name__ == "__main__":
    run()
