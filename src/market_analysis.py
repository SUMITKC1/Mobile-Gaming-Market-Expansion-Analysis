import os
import sys
from typing import Tuple, Dict

import numpy as np
import pandas as pd


DATA_PATH = os.path.join("data", "market_data.csv")


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load dataset from CSV. If missing or empty, create dummy data.

    Expected columns: region, platform, daily_active_users, monthly_active_users,
    revenue, paying_users, feature_adoption_rate, acquisition_cost (optional)
    """
    if os.path.exists(path) and os.path.getsize(path) > 0:
        df = pd.read_csv(path)
    else:
        rng = np.random.default_rng(42)
        regions = ["NA", "EU", "APAC", "LATAM"]
        platforms = ["Android", "iOS"]
        rows = []
        for region in regions:
            for platform in platforms:
                for month in pd.period_range("2024-01", "2024-06", freq="M"):
                    mau = int(rng.integers(50_000, 300_000))
                    dau = int(max(1, rng.normal(0.2, 0.05)) * mau)
                    paying = int(max(1, rng.beta(2, 8)) * mau)
                    arppu = float(max(0.5, rng.normal(8.0, 2.0)))
                    revenue = float(paying * arppu)
                    adoption = float(np.clip(rng.normal(0.35, 0.15), 0.01, 0.95))
                    cac = float(np.clip(rng.normal(1.2, 0.4), 0.2, 3.0))
                    rows.append({
                        "region": region,
                        "platform": platform,
                        "month": str(month),
                        "daily_active_users": dau,
                        "monthly_active_users": mau,
                        "revenue": revenue,
                        "paying_users": paying,
                        "feature_adoption_rate": adoption,
                        "acquisition_cost": cac,
                    })
        df = pd.DataFrame(rows)

    # Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Optional month handling if not present
    if "month" not in df.columns:
        df["month"] = pd.Timestamp.today().to_period("M").astype(str)

    # Coerce types safely
    numeric_cols = [
        "daily_active_users",
        "monthly_active_users",
        "revenue",
        "paying_users",
        "feature_adoption_rate",
        "acquisition_cost",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill minimal NaNs
    fill_values: Dict[str, float] = {
        "daily_active_users": 0,
        "monthly_active_users": 0,
        "revenue": 0.0,
        "paying_users": 0,
        "feature_adoption_rate": 0.0,
        "acquisition_cost": np.nan,  # optional
    }
    for col, val in fill_values.items():
        if col in df.columns:
            df[col] = df[col].fillna(val)

    return df


def calculate_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """Compute DAU/MAU, ARPU, ARPPU, funnel conversion.

    Returns KPI dataframe grouped by region, platform, and month (if available).
    """
    required = [
        "region",
        "platform",
        "daily_active_users",
        "monthly_active_users",
        "revenue",
        "paying_users",
    ]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    group_keys = [c for c in ["region", "platform", "month"] if c in df.columns]

    work = df.copy()
    if "month" in work.columns:
        # Parse to datetime, drop invalid, then convert to monthly period string
        parsed = pd.to_datetime(work["month"], errors="coerce")
        work = work.loc[parsed.notna()].copy()
        work["month"] = parsed.loc[parsed.notna()].dt.to_period("M").astype(str)

    grouped = work.groupby(group_keys, dropna=False, as_index=False).agg({
        "daily_active_users": "sum",
        "monthly_active_users": "sum",
        "revenue": "sum",
        "paying_users": "sum",
    })

    # KPI calculations
    dau = grouped["daily_active_users"].replace(0, np.nan)
    mau = grouped["monthly_active_users"].replace(0, np.nan)
    revenue = grouped["revenue"].astype(float)
    payers = grouped["paying_users"].replace(0, np.nan)

    grouped["dau_mau_ratio"] = (dau / mau).fillna(0.0)
    grouped["arpu"] = (revenue / mau).fillna(0.0)
    grouped["arppu"] = (revenue / payers).fillna(0.0)

    grouped["funnel_conversion"] = (grouped["paying_users"] / grouped["monthly_active_users"].replace(0, np.nan)).fillna(0.0)

    ordered_cols = group_keys + [
        "daily_active_users",
        "monthly_active_users",
        "revenue",
        "paying_users",
        "dau_mau_ratio",
        "arpu",
        "arppu",
        "funnel_conversion",
    ]
    return grouped[ordered_cols]


def cohort_analysis(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a simple acquisition cohort and retention-like analysis.

    This function approximates cohorts by first observed month per region-platform.
    It returns two DataFrames:
      - cohorts: cohort_size and revenue by cohort-month index
      - ltv: cumulative revenue per user by cohort over time (proxy LTV)
    """
    for col in ["region", "platform", "month", "monthly_active_users", "revenue"]:
        if col not in df.columns:
            raise ValueError(f"Missing required column for cohort analysis: {col}")

    temp = df.copy()

    # Parse month to datetime and drop invalid
    month_dt = pd.to_datetime(temp["month"], errors="coerce")
    temp = temp.loc[month_dt.notna()].copy()
    if temp.empty:
        return temp, temp

    # Build PeriodIndex for safe arithmetic
    temp["month_pi"] = month_dt.loc[month_dt.notna()].dt.to_period("M")

    # Determine cohort month per region-platform as first month seen (Period)
    temp["cohort_pi"] = temp.groupby(["region", "platform"])['month_pi'].transform('min')

    # Compute cohort index as integer month difference (vectorized)
    temp["cohort_index"] = (temp["month_pi"].astype('int64') - temp["cohort_pi"].astype('int64')).astype(int)

    # String labels for readability
    temp["month"] = temp["month_pi"].astype(str)
    temp["cohort"] = temp["cohort_pi"].astype(str)

    # Aggregate by cohort and index
    cohorts = temp.groupby(["region", "platform", "cohort", "cohort_index"], as_index=False).agg({
        "monthly_active_users": "sum",
        "revenue": "sum",
    }).rename(columns={
        "monthly_active_users": "cohort_users",
        "revenue": "cohort_revenue",
    })

    if cohorts.empty:
        return cohorts, cohorts

    # Compute cohort_size at index 0
    cohort_sizes = cohorts[cohorts["cohort_index"] == 0][["region", "platform", "cohort", "cohort_users"]]
    cohort_sizes = cohort_sizes.rename(columns={"cohort_users": "cohort_size"})

    # Merge sizes and compute retention proxy (users_t / users_0)
    cohorts = cohorts.merge(cohort_sizes, on=["region", "platform", "cohort"], how="left")
    cohorts["retention_rate"] = (cohorts["cohort_users"] / cohorts["cohort_size"].replace(0, np.nan)).fillna(0.0)

    # LTV proxy: cumulative revenue / cohort_size
    cohorts = cohorts.sort_values(["region", "platform", "cohort", "cohort_index"])
    cohorts["cumulative_revenue"] = cohorts.groupby(["region", "platform", "cohort"])['cohort_revenue'].cumsum()
    cohorts["ltv"] = (cohorts["cumulative_revenue"] / cohorts["cohort_size"].replace(0, np.nan)).fillna(0.0)

    # Summarize LTV by latest available index per cohort
    ltv = cohorts.groupby(["region", "platform", "cohort"], as_index=False).agg({
        "ltv": "last",
        "cohort_size": "first",
    })

    return cohorts, ltv


def _print_kpi_summary(kpis: pd.DataFrame) -> None:
    with pd.option_context("display.max_columns", None, "display.width", 120):
        print("\nKPI Summary by Region, Platform, Month:\n")
        print(kpis.to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    try:
        df = load_data()
        kpis = calculate_kpis(df)
        _print_kpi_summary(kpis)

        if {"month", "region", "platform"}.issubset(df.columns):
            cohorts, ltv = cohort_analysis(df)
            if not (cohorts is None or isinstance(cohorts, pd.DataFrame) and cohorts.empty):
                print("\nCohort Analysis (head):\n")
                print(cohorts.head(12).to_string(index=False))
            if not (ltv is None or isinstance(ltv, pd.DataFrame) and ltv.empty):
                print("\nLTV by Cohort (head):\n")
                print(ltv.head(12).to_string(index=False))

        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
