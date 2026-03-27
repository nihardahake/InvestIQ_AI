# services/recommender.py

import pandas as pd
import numpy as np
from utils.data_fetcher import fetch_all_stocks
from utils.feature_engine import build_feature_dataframe
from utils.stock_universe import EQUITY_STOCKS, DEBT_STOCKS, GOLD_STOCKS


# ----------------------------------------
# Step 3.1 — Risk band
# ----------------------------------------
def get_volatility_band(risk_score: int) -> tuple:

    if risk_score < 40:
        return (0, 22)
    elif risk_score < 70:
        return (0, 35)
    else:
        return (0, 999)


# ----------------------------------------
# Step 3.2 — Composite score
# ----------------------------------------
def compute_composite_score(row: pd.Series) -> float:

    score = (
        row["sharpe"] * 0.40 +
        row["momentum"] * 0.30 +
        row["annual_return"] * 0.30
    )

    return round(float(score), 4)


# ----------------------------------------
# Step 3.3 — Sector diversification
# ----------------------------------------
def apply_sector_diversification(df: pd.DataFrame, max_per_sector: int = 1):

    seen_sectors = {}
    selected = []

    for ticker, row in df.iterrows():
        sector = row["sector"]

        if sector not in seen_sectors:
            seen_sectors[sector] = 0

        if seen_sectors[sector] < max_per_sector:
            selected.append(ticker)
            seen_sectors[sector] += 1

    return df.loc[selected]


# ----------------------------------------
# Step 3.4 — MAIN FUNCTION
# ----------------------------------------
def recommend_stocks(
    allocation: dict,
    risk_score: int,
    amount: float,
    top_n: int = 4
) -> dict:

    print("Fetching stock data...")
    all_data = fetch_all_stocks()

    print("Computing features...")
    features_df = build_feature_dataframe(all_data)

    # ----------------------------------------
    # Add composite score
    # ----------------------------------------
    features_df["composite_score"] = features_df.apply(
        compute_composite_score, axis=1
    )

    # ----------------------------------------
    # Get volatility band
    # ----------------------------------------
    vol_min, vol_max = get_volatility_band(risk_score)

    # ========================================
    # EQUITY
    # ========================================
    equity_df = features_df[
        features_df.index.isin(EQUITY_STOCKS)
    ].copy()

    equity_filtered = equity_df[
        (equity_df["volatility"] >= vol_min) &
        (equity_df["volatility"] <= vol_max)
    ]

    # fallback
    if len(equity_filtered) < top_n:
        print("⚠️ Volatility filter too strict, relaxing...")
        equity_filtered = equity_df.copy()

    equity_sorted = equity_filtered.sort_values(
        "composite_score", ascending=False
    )

    equity_diverse = apply_sector_diversification(
        equity_sorted, max_per_sector=1
    )

    equity_picks = equity_diverse.head(top_n)

    # ========================================
    # DEBT
    # ========================================
    debt_df = features_df[
        features_df.index.isin(DEBT_STOCKS)
    ].copy()

    debt_picks = debt_df.sort_values(
        "composite_score", ascending=False
    ).head(2)

    # ========================================
    # GOLD
    # ========================================
    gold_df = features_df[
        features_df.index.isin(GOLD_STOCKS)
    ].copy()

    gold_picks = gold_df.sort_values(
        "composite_score", ascending=False
    ).head(1)

    # ========================================
    # AMOUNT CALCULATION
    # ========================================
    equity_amount = amount * allocation.get("equity", 60) / 100
    debt_amount   = amount * allocation.get("debt", 30) / 100
    gold_amount   = amount * allocation.get("gold", 10) / 100

    equity_per_stock = (
        round(equity_amount / len(equity_picks), 2)
        if len(equity_picks) > 0 else 0
    )

    debt_per_stock = (
        round(debt_amount / len(debt_picks), 2)
        if len(debt_picks) > 0 else 0
    )

    gold_per_stock = (
        round(gold_amount / len(gold_picks), 2)
        if len(gold_picks) > 0 else 0
    )

    # ========================================
    # FINAL OUTPUT
    # ========================================
    result = {
        "equity": {
            "stocks": equity_picks.index.tolist(),
            "total_amount": round(equity_amount, 2),
            "per_stock": equity_per_stock,
            "details": equity_picks[[
                "sector", "annual_return", "sharpe", "momentum"
            ]].to_dict(orient="index")
        },
        "debt": {
            "stocks": debt_picks.index.tolist(),
            "total_amount": round(debt_amount, 2),
            "per_stock": debt_per_stock,
            "details": debt_picks[[
                "sector", "annual_return", "sharpe", "momentum"
            ]].to_dict(orient="index")
        },
        "gold": {
            "stocks": gold_picks.index.tolist(),
            "total_amount": round(gold_amount, 2),
            "per_stock": gold_per_stock,
            "details": gold_picks[[
                "sector", "annual_return", "sharpe", "momentum"
            ]].to_dict(orient="index")
        },
        "meta": {
            "risk_score": risk_score,
            "volatility_band": f"{vol_min}-{vol_max}%",
            "total_invested": round(amount, 2)
        }
    }

    return result