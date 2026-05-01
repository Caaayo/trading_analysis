"""
data.py
-------
Responsible for one thing: fetching and returning price data.

To add a new ticker, just add it to TICKERS below.
To change the start year, change START_YEAR.
"""

import pandas as pd
import yfinance as yf
from datetime import date

# ── Configuration ─────────────────────────────────────────────────────────────

TICKERS      = ["MU", "AMD", "SPY"]
START_YEAR   = 2000
PERIOD_YEARS = 4          # how many years per regime period

# ── Internal helpers ───────────────────────────────────────────────────────────

def _download_prices() -> pd.DataFrame:
    """Download daily close prices for all tickers from Yahoo Finance."""
    today = date.today()
    df = yf.download(
        TICKERS,
        start=f"{START_YEAR}-01-01",
        end=today,
        progress=False,
    )
    df.index = pd.to_datetime(df.index)
    return df


def _build_regimes(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Slice the full price DataFrame into fixed-length calendar periods.

    Returns a dict like:
        { "2000–2003": <DataFrame>, "2004–2007": <DataFrame>, ... }
    """
    today    = date.today()
    end_year = today.year
    regimes  = {}

    for year in range(START_YEAR, end_year + 1, PERIOD_YEARS):
        last_year  = min(year + PERIOD_YEARS - 1, end_year)
        end_date   = today if last_year >= end_year else f"{last_year}-12-31"
        label      = f"{year}–{last_year}"
        regimes[label] = df.loc[f"{year}-01-01":end_date]

    return regimes


# ── Public API ─────────────────────────────────────────────────────────────────

def load_data() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Download price data and build regime periods.

    Returns
    -------
    df      : full price DataFrame (MultiIndex columns: metric × ticker)
    regimes : dict of label → sliced DataFrame
    """
    df      = _download_prices()
    regimes = _build_regimes(df)
    return df, regimes
