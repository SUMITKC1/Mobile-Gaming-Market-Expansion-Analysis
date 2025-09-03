import os
from typing import List, Optional

import pandas as pd
import numpy as np
import argparse

DATA_DIR = "data"
OUTPUT_CSV = os.path.join(DATA_DIR, "market_data.csv")
RAW_FILES = [
    os.path.join(DATA_DIR, "mobile_game_inapp_purchases.csv"),
    os.path.join(DATA_DIR, "mobile_game_inapp_purchases.json"),
    os.path.join(DATA_DIR, "mobile_game_inapp_purchases.xlsx"),
]

# Assumptions when only purchase data is available (no full active base provided)
DEFAULT_FUNNEL_CONVERSION = 0.15  # paying_users / MAU ≈ 15%
DEFAULT_STICKINESS = 0.20         # DAU / MAU ≈ 20%

COUNTRY_TO_REGION = {
    # Americas
    "United States": "NA", "Canada": "NA", "Mexico": "LATAM", "Brazil": "LATAM", "Argentina": "LATAM", "Chile": "LATAM",
    # Europe
    "United Kingdom": "EU", "Germany": "EU", "France": "EU", "Italy": "EU", "Spain": "EU", "Norway": "EU", "Switzerland": "EU", "Sweden": "EU", "Netherlands": "EU", "Poland": "EU",
    # APAC
    "China": "APAC", "Japan": "APAC", "South Korea": "APAC", "India": "APAC", "Australia": "APAC", "New Zealand": "APAC", "Singapore": "APAC", "Indonesia": "APAC", "Philippines": "APAC", "Vietnam": "APAC",
    # Middle East & Africa (map to closest, or define own bucket as needed)
    "United Arab Emirates": "MEA", "Saudi Arabia": "MEA", "Turkey": "MEA", "South Africa": "MEA", "Egypt": "MEA",
}

DEVICE_TO_PLATFORM = {
    "Android": "Android",
    "iOS": "iOS",
    "iPhone": "iOS",
    "iPad": "iOS",
}


def read_raw_sources(paths: List[str]) -> List[pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    for path in paths:
        if not os.path.exists(path):
            continue
        ext = os.path.splitext(path)[1].lower()
        try:
            if ext == ".csv":
                df = pd.read_csv(path)
            elif ext == ".json":
                df = pd.read_json(path, lines=False)
            elif ext in {".xlsx", ".xls"}:
                df = pd.read_excel(path)
            else:
                continue
            if not df.empty:
                df.columns = [c.strip() for c in df.columns]
                frames.append(df)
        except Exception:
            continue
    return frames


def normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    colmap = {
        "UserID": "user_id",
        "Country": "country",
        "Device": "device",
        "LastPurchaseDate": "last_purchase_date",
        "InAppPurchaseAmount": "purchase_amount",
        "userid": "user_id",
        "country": "country",
        "device": "device",
        "lastpurchasedate": "last_purchase_date",
        "last_purchase_date": "last_purchase_date",
        "inapppurchaseamount": "purchase_amount",
        "in_app_purchase_amount": "purchase_amount",
        "amount": "purchase_amount",
    }
    renamed = {c: colmap.get(c, c) for c in df.columns}
    df = df.rename(columns=renamed)

    required = ["user_id", "country", "device", "last_purchase_date", "purchase_amount"]
    for col in required:
        if col not in df.columns:
            df[col] = np.nan

    df["purchase_amount"] = pd.to_numeric(df["purchase_amount"], errors="coerce").fillna(0.0)
    df["last_purchase_date"] = pd.to_datetime(df["last_purchase_date"], errors="coerce")

    df["month"] = df["last_purchase_date"].dt.to_period("M").astype(str)

    df["platform"] = df["device"].map(DEVICE_TO_PLATFORM).fillna(
        df.get("platform", pd.Series(index=df.index, dtype=object))
    )

    df["region"] = df["country"].map(COUNTRY_TO_REGION).fillna("Other")

    keep_cols = ["user_id", "region", "platform", "month", "purchase_amount"]
    return df[keep_cols]


def aggregate_to_market_schema(df: pd.DataFrame, funnel_conversion: float, stickiness: float) -> pd.DataFrame:
    grouped = df.groupby(["region", "platform", "month"], as_index=False).agg({
        "user_id": pd.Series.nunique,
        "purchase_amount": "sum",
    }).rename(columns={
        "user_id": "paying_users",
        "purchase_amount": "revenue",
    })

    fc = max(funnel_conversion, 1e-6)
    grouped["monthly_active_users"] = (grouped["paying_users"] / fc).round().astype(int)
    grouped["daily_active_users"] = (grouped["monthly_active_users"] * stickiness).round().astype(int)

    grouped["feature_adoption_rate"] = np.nan
    grouped["acquisition_cost"] = np.nan

    cols = [
        "region", "platform", "month",
        "daily_active_users", "monthly_active_users",
        "revenue", "paying_users",
        "feature_adoption_rate", "acquisition_cost",
    ]
    return grouped[cols]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest raw mobile game purchase data into market_data.csv")
    parser.add_argument("--inputs", nargs="*", default=RAW_FILES, help="List of input files (csv/json/xlsx)")
    parser.add_argument("--output", default=OUTPUT_CSV, help="Output CSV path")
    parser.add_argument("--funnel-conversion", type=float, default=DEFAULT_FUNNEL_CONVERSION, help="Assumed paying_users / MAU conversion (0-1)")
    parser.add_argument("--stickiness", type=float, default=DEFAULT_STICKINESS, help="Assumed DAU / MAU (0-1)")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    frames = read_raw_sources(args.inputs)
    if not frames:
        print("No raw data files found to ingest.")
        return 1

    combined = pd.concat(frames, ignore_index=True, sort=False)
    normalized = normalize_schema(combined)

    # Drop rows without a valid month or platform
    parsed_month = pd.to_datetime(normalized["month"], errors="coerce")
    normalized = normalized.loc[parsed_month.notna() & normalized["platform"].notna()].copy()

    aggregated = aggregate_to_market_schema(normalized, args.funnel_conversion, args.stickiness)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    aggregated.to_csv(args.output, index=False)

    print(f"Wrote aggregated dataset: {args.output} ({len(aggregated)} rows)")
    print(f"Assumptions: funnel_conversion={args.funnel_conversion}, stickiness={args.stickiness}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
