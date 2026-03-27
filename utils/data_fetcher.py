# utils/data_fetcher.py

import yfinance as yf
import pandas as pd
import numpy as np
from utils.stock_universe import EQUITY_STOCKS, DEBT_STOCKS, GOLD_STOCKS


# -----------------------------
# 🔹 Fetch single stock
# -----------------------------
def fetch_stock_data(ticker: str, period: str = "5y") -> pd.DataFrame | None:
    """
    Fetch historical OHLCV data for a single ticker.
    Returns None if fetch fails or data is too short.
    """
    try:
        data = yf.download(ticker, period=period, interval="1d", progress=False)

        # ✅ FIXED: reduced requirement from 500 → 200
        if len(data) < 200:
            print(f"Skipping {ticker} — not enough history ({len(data)} days)")
            return None

        return data

    except Exception as e:
        print(f"Failed to fetch {ticker}: {e}")
        return None


# -----------------------------
# 🔹 Fetch all stocks
# -----------------------------
def fetch_all_stocks() -> dict:
    """
    Fetches data for all stocks in the universe.
    Returns a dict: { "RELIANCE.NS": DataFrame, ... }
    """
    all_data = {}
    all_tickers = EQUITY_STOCKS + DEBT_STOCKS + GOLD_STOCKS

    print(f"Fetching data for {len(all_tickers)} stocks...\n")

    for ticker in all_tickers:
        print(f"Fetching {ticker}...")
        data = fetch_stock_data(ticker)

        if data is not None:
            all_data[ticker] = data

    print(f"\nSuccessfully fetched {len(all_data)} / {len(all_tickers)} stocks\n")
    return all_data


# -----------------------------
# 🔹 Clean stock data
# -----------------------------
def clean_stock_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans a single stock's DataFrame:
    - keeps only Close prices
    - fills gaps
    - removes NaN
    """
    df = data[["Close"]].copy()

    # Forward fill missing values
    df = df.ffill()

    # Drop remaining NaN
    df = df.dropna()

    return df


# -----------------------------
# 🔹 Calculate returns
# -----------------------------
def get_daily_returns(data: pd.DataFrame) -> pd.Series:

    if data is None or data.empty:
        return pd.Series()

    clean_data = clean_stock_data(data)

    if clean_data is None or clean_data.empty:
        return pd.Series()

    # ✅ THE FIX — extract Close as a Series, not the whole DataFrame
    close = clean_data["Close"].squeeze()  # squeeze() forces it to 1D Series

    returns = close.pct_change().dropna()

    return returns