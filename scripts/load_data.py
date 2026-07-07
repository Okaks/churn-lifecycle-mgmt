"""
One-time loader: reads the engineered CSV and writes it to the customers table.

Run from project root:
    python -m scripts.load_data                 # loads if empty, refuses to overwrite
    python -m scripts.load_data --force         # truncates and reloads

The pipeline (Algorithm 3.1) reads from the customers table, not the CSV,
matching the three-tier architecture in Chapter 3, section 3.5.1.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd
from sqlalchemy import text

from src.config import RAW_DATASET_FILE, TABLE_CUSTOMERS
from src.database import create_all_tables, engine


def _current_row_count() -> int:
    with engine.connect() as conn:
        result = conn.execute(text(f'SELECT COUNT(*) FROM "{TABLE_CUSTOMERS}"'))
        return int(result.scalar_one())


def _truncate() -> None:
    with engine.begin() as conn:
        conn.execute(
            text(f'TRUNCATE "{TABLE_CUSTOMERS}" RESTART IDENTITY CASCADE')
        )


def _print_class_balance(total: int) -> None:
    """Verify the loaded data matches Chapter 3, Table 3.2."""
    with engine.connect() as conn:
        result = conn.execute(
            text(
                f'SELECT "Exited", COUNT(*) AS n '
                f'FROM "{TABLE_CUSTOMERS}" '
                f'GROUP BY "Exited" ORDER BY "Exited"'
            )
        )
        print("Class distribution (compare with Chapter 3, Table 3.2):")
        for exited, count in result:
            label = "Retained" if exited == 0 else "Churned"
            pct = count / total * 100
            print(f"  {label} (Exited={exited}): {count:,} ({pct:.2f}%)")


def load(force: bool = False) -> None:
    if not RAW_DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Expected engineered CSV at {RAW_DATASET_FILE}. "
            "Copy Churn_Modelling_Engineered.csv into data/raw/ and try again."
        )

    print("Creating tables if they do not exist...")
    create_all_tables()

    existing = _current_row_count()
    if existing > 0:
        if not force:
            print(
                f"Table '{TABLE_CUSTOMERS}' already has {existing:,} rows. "
                "Re-run with --force to truncate and reload."
            )
            _print_class_balance(existing)
            return
        print(f"Truncating existing {existing:,} rows...")
        _truncate()

    print(f"Reading {RAW_DATASET_FILE}...")
    df = pd.read_csv(RAW_DATASET_FILE)
    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns from CSV.")

    print(f"Writing to '{TABLE_CUSTOMERS}' table in Neon Postgres...")
    df.to_sql(
        name=TABLE_CUSTOMERS,
        con=engine,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=500,
    )

    final = _current_row_count()
    print(f"Done. {final:,} rows now in '{TABLE_CUSTOMERS}'.")
    _print_class_balance(final)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load engineered churn dataset into Postgres.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Truncate and reload if the table already has rows.",
    )
    args = parser.parse_args()

    try:
        load(force=args.force)
    except Exception as exc:  # noqa: BLE001 — top-level entry point
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
