"""
analysis.py
-----------
Pure analysis functions — no Dash, no plotting, no side effects.

Every function takes data in and returns a result.
This is the place to add new indicators, metrics, or trade logic.

Quick reference
---------------
compute_smas()          → dict of SMA window → price DataFrame
compute_crossovers()    → dict of ticker → (Ns, Nl) → crossover event Series
build_trades()          → DataFrame of completed trades for one strategy
compute_metrics()       → dict of metric name → formatted string
build_equity_curve()    → DataFrame with columns [date, equity]
"""

import numpy as np
import pandas as pd

from data import TICKERS

# ── SMA windows ───────────────────────────────────────────────────────────────
# To add a new window, just add the number to the appropriate list.

SMALL_WINDOWS = [20, 50, 75]
LARGE_WINDOWS = [100, 150, 200]


# ── SMAs ──────────────────────────────────────────────────────────────────────

def compute_smas(df: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """
    Compute all SMAs for every window size (small + large).

    Parameters
    ----------
    df : full price DataFrame from load_data()

    Returns
    -------
    smas : { window_size: DataFrame of rolling means, one column per ticker }
    """
    all_windows = SMALL_WINDOWS + LARGE_WINDOWS
    return {
        N: df["Close"].rolling(window=N, min_periods=N).mean()
        for N in all_windows
    }


# ── Crossover events ───────────────────────────────────────────────────────────

def compute_crossovers(
    df: pd.DataFrame,
    smas: dict[int, pd.DataFrame],
) -> dict[str, dict[tuple[int, int], pd.Series]]:
    """
    Detect golden cross (+2) and death cross (-2) events for every
    ticker × (small SMA, large SMA) combination.

    A golden cross occurs when the fast SMA crosses above the slow SMA.
    A death cross occurs when the fast SMA crosses below the slow SMA.

    Returns
    -------
    crossovers : { ticker: { (Ns, Nl): Series of crossover events } }
    """
    crossovers = {ticker: {} for ticker in TICKERS}

    for ticker in TICKERS:
        for Ns in SMALL_WINDOWS:
            for Nl in LARGE_WINDOWS:
                diff       = smas[Ns][ticker] - smas[Nl][ticker]
                sign_state = pd.Series(np.where(diff > 0, 1, -1), index=diff.index)
                crossovers[ticker][(Ns, Nl)] = sign_state.diff()

    return crossovers


# ── Trade construction ─────────────────────────────────────────────────────────

def build_trades(
    ticker: str,
    Ns: int,
    Nl: int,
    df: pd.DataFrame,
    crossovers: dict,
) -> pd.DataFrame:
    """
    Simulate trades for one ticker + SMA pair.

    Rules
    -----
    - Enter long on a golden cross.
    - Exit on the next death cross.
    - Ignore any golden cross while already in a trade.
    - Ignore any death cross while not in a trade.
    - Open trades at the end of history are discarded (no partial trades).

    Returns
    -------
    DataFrame with columns:
        entry_date, exit_date, entry_price, exit_price, return, duration_days
    """
    price_series = df["Close"][ticker]
    events       = crossovers[ticker][(Ns, Nl)]

    # Collect all signal dates into one sorted DataFrame
    rows = []
    for d in events[events == 2].index:
        rows.append({"date": d, "signal": "golden", "price": price_series.loc[d]})
    for d in events[events == -2].index:
        rows.append({"date": d, "signal": "death",  "price": price_series.loc[d]})

    if not rows:
        return pd.DataFrame()

    signal_df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    trades   = []
    in_trade = False
    entry_date = entry_price = None

    for _, row in signal_df.iterrows():
        if row["signal"] == "golden" and not in_trade:
            entry_date  = row["date"]
            entry_price = row["price"]
            in_trade    = True

        elif row["signal"] == "death" and in_trade:
            trades.append({
                "entry_date":   entry_date,
                "exit_date":    row["date"],
                "entry_price":  entry_price,
                "exit_price":   row["price"],
                "return":       (row["price"] / entry_price) - 1,
                "duration_days": (row["date"] - entry_date).days,
            })
            in_trade = False

    return pd.DataFrame(trades)


# ── Performance metrics ────────────────────────────────────────────────────────

def compute_metrics(trades: pd.DataFrame) -> dict[str, str]:
    """
    Compute performance metrics from a completed trades DataFrame.

    Returns a dict of human-readable strings, ready to display.
    Returns empty dict if there are no trades.

    Metrics
    -------
    Total Return    : compounded return over all trades
    Ann. Return     : annualized using total days invested
    Max Drawdown    : deepest peak-to-trough loss on the equity curve
    Win Rate        : fraction of trades with positive return
    Trade Sharpe    : Sharpe ratio scaled to trades-per-year frequency
    # Trades        : count of completed round-trip trades
    """
    if trades.empty:
        return {}

    r     = trades["return"].values
    eq    = np.cumprod(1 + r)

    # Total return
    total_ret = eq[-1] - 1

    # Annualized return (based on days actually invested)
    years   = trades["duration_days"].sum() / 365
    ann_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else np.nan

    # Max drawdown
    running_max = np.maximum.accumulate(eq)
    max_dd      = ((eq - running_max) / running_max).min()

    # Win rate
    win_rate = (r > 0).mean()

    # Trade Sharpe
    mean_r, std_r = r.mean(), r.std(ddof=1)
    if std_r > 0 and years > 0:
        trades_per_year = len(r) / years
        sharpe = (mean_r / std_r) * np.sqrt(trades_per_year)
    else:
        sharpe = np.nan

    return {
        "Total Return": f"{total_ret:.1%}",
        "Ann. Return":  f"{ann_ret:.1%}",
        "Max Drawdown": f"{max_dd:.1%}",
        "Win Rate":     f"{win_rate:.1%}",
        "Trade Sharpe": f"{sharpe:.2f}",
        "# Trades":     str(len(r)),
    }


# ── Equity curve ───────────────────────────────────────────────────────────────

def build_equity_curve(trades: pd.DataFrame) -> pd.DataFrame:
    """
    Build a time-indexed equity curve from a trades DataFrame.

    Starts at $1 and compounds each trade's return on exit.

    Returns
    -------
    DataFrame with columns [date, equity], or empty DataFrame if no trades.
    """
    if trades.empty:
        return pd.DataFrame(columns=["date", "equity"])

    equity = np.cumprod(1 + trades["return"].values)
    return pd.DataFrame({"date": trades["exit_date"], "equity": equity})
