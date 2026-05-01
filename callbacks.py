"""
callbacks.py
------------
Wires user interactions (dropdown changes) to outputs (charts, metrics, table).

Each callback follows this pattern:
    1. User changes a dropdown  →  callback fires
    2. Callback calls analysis functions to get data
    3. Callback returns figures / values to the layout

To add a new interactive element:
    1. Add it to app.py with an id.
    2. Add an Output(...) for it here.
    3. Compute and return the value at the end of the callback.
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Input, Output
import pandas as pd

from analysis import build_trades, compute_metrics, build_equity_curve
from app import COLORS

# Shared plotly theme applied to every figure
_LAYOUT_BASE = dict(
    paper_bgcolor = COLORS["bg"],
    plot_bgcolor  = COLORS["bg"],
    font          = dict(color=COLORS["text"]),
    margin        = dict(t=40, b=20, l=10, r=10),
    legend        = dict(bgcolor="rgba(0,0,0,0)"),
    xaxis         = dict(gridcolor=COLORS["grid"], showgrid=True),
    yaxis         = dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"]),
)


def register_callbacks(app, df, regimes, smas, crossovers):
    """
    Attach all callbacks to the Dash app instance.
    Called once at startup from main.py.

    Parameters
    ----------
    app        : Dash app instance
    df         : full price DataFrame
    regimes    : dict of period label → sliced DataFrame
    smas       : dict of window size → SMA DataFrame
    crossovers : dict of ticker → (Ns, Nl) → crossover event Series
    """

    # ── Populate the period dropdown on load ──────────────────────────────────

    @app.callback(
        Output("regime-dropdown", "options"),
        Output("regime-dropdown", "value"),
        Input("ticker-dropdown", "value"),   # any input triggers this once on load
    )
    def populate_regime_dropdown(_ticker):
        options = [{"label": lbl, "value": lbl} for lbl in regimes.keys()]
        default = list(regimes.keys())[-1]   # most recent period
        return options, default

    # ── Main callback: update everything when any dropdown changes ────────────

    @app.callback(
        # Metric cards
        Output("m-total-return", "children"),
        Output("m-ann-return",   "children"),
        Output("m-max-dd",       "children"),
        Output("m-win-rate",     "children"),
        Output("m-sharpe",       "children"),
        Output("m-num-trades",   "children"),
        # Charts
        Output("price-chart",    "figure"),
        Output("equity-chart",   "figure"),
        # Table
        Output("trades-table",   "children"),
        # Inputs
        Input("ticker-dropdown",    "value"),
        Input("sma-small-dropdown", "value"),
        Input("sma-large-dropdown", "value"),
        Input("regime-dropdown",    "value"),
    )
    def update_dashboard(ticker, Ns, Nl, regime_label):
        # Guard: regime_label may be None on first load
        if regime_label is None or regime_label not in regimes:
            empty_fig = go.Figure(layout=_LAYOUT_BASE)
            return "—", "—", "—", "—", "—", "—", empty_fig, empty_fig, ""

        # ── Compute trades & metrics ──────────────────────────────────────────
        trades  = build_trades(ticker, Ns, Nl, df, crossovers)
        metrics = compute_metrics(trades)
        equity  = build_equity_curve(trades)

        # ── Price chart ───────────────────────────────────────────────────────
        price_fig = _build_price_chart(ticker, Ns, Nl, regime_label, equity)

        # ── Full-history equity chart ─────────────────────────────────────────
        equity_fig = _build_equity_chart(equity)

        # ── Trades table ──────────────────────────────────────────────────────
        trades_table = _build_trades_table(trades)

        return (
            metrics.get("Total Return", "—"),
            metrics.get("Ann. Return",  "—"),
            metrics.get("Max Drawdown", "—"),
            metrics.get("Win Rate",     "—"),
            metrics.get("Trade Sharpe", "—"),
            metrics.get("# Trades",     "—"),
            price_fig,
            equity_fig,
            trades_table,
        )

    # ── Figure builders ───────────────────────────────────────────────────────
    # These are inner functions so they can access df / smas / crossovers /
    # regimes from the enclosing scope without passing them as arguments.

    def _build_price_chart(ticker, Ns, Nl, regime_label, equity):
        """Price + SMAs + crossover markers + equity overlay for the selected period."""
        regime_df  = regimes[regime_label]
        regime_idx = regime_df.index

        price  = regime_df["Close"][ticker]
        sma_s  = smas[Ns].loc[regime_idx][ticker]
        sma_l  = smas[Nl].loc[regime_idx][ticker]
        events = crossovers[ticker][(Ns, Nl)].loc[regime_idx]
        golden = events[events ==  2].index
        death  = events[events == -2].index

        fig = make_subplots(specs=[[{"secondary_y": True}]])

        # Price line
        fig.add_trace(go.Scatter(
            x=price.index, y=price,
            mode="lines", name="Close",
            line=dict(color=COLORS["text"], width=1.5),
        ))

        # Fast SMA
        fig.add_trace(go.Scatter(
            x=sma_s.index, y=sma_s,
            mode="lines", name=f"SMA {Ns}",
            line=dict(color="#4fc3f7", dash="dash", width=1.2),
        ))

        # Slow SMA
        fig.add_trace(go.Scatter(
            x=sma_l.index, y=sma_l,
            mode="lines", name=f"SMA {Nl}",
            line=dict(color="#f48fb1", dash="dash", width=1.2),
        ))

        # Golden cross markers
        fig.add_trace(go.Scatter(
            x=golden, y=price.loc[golden],
            mode="markers", name="Golden Cross",
            marker=dict(symbol="triangle-up", size=11, color=COLORS["gold"]),
        ))

        # Death cross markers
        fig.add_trace(go.Scatter(
            x=death, y=price.loc[death],
            mode="markers", name="Death Cross",
            marker=dict(symbol="triangle-down", size=11, color=COLORS["red"]),
        ))

        # Equity curve overlay (regime slice only)
        if not equity.empty:
            eq_slice = equity[equity["date"].isin(regime_idx)]
            if not eq_slice.empty:
                fig.add_trace(go.Scatter(
                    x=eq_slice["date"], y=eq_slice["equity"],
                    mode="lines", name="Equity ($1)",
                    line=dict(color=COLORS["accent"], width=2.5),
                ), secondary_y=True)

        fig.update_layout(
            title=dict(
                text=f"{ticker} · SMA {Ns}/{Nl} · {regime_label}",
                font=dict(size=14, color=COLORS["accent"]),
            ),
            **_LAYOUT_BASE,
        )
        fig.update_yaxes(title_text="Price ($)",         secondary_y=False,
                         gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"])
        fig.update_yaxes(title_text="Equity ($1 start)", secondary_y=True,
                         gridcolor="rgba(0,0,0,0)")
        return fig

    def _build_equity_chart(equity):
        """Full-history equity curve, filled area."""
        fig = go.Figure()
        fig.update_layout(
            title=dict(
                text="Equity Curve — full history",
                font=dict(size=13, color=COLORS["accent"]),
            ),
            **_LAYOUT_BASE,
        )

        if not equity.empty:
            fig.add_trace(go.Scatter(
                x=equity["date"], y=equity["equity"],
                mode="lines", name="Equity",
                fill="tozeroy",
                line=dict(color=COLORS["accent"], width=2),
                fillcolor="rgba(0,229,255,0.08)",
            ))
            fig.add_hline(y=1, line_dash="dot",
                          line_color=COLORS["muted"], opacity=0.5)

        return fig

    def _build_trades_table(trades):
        """Scrollable trades table with color-coded returns."""
        from dash import html

        if trades.empty:
            return html.P(
                "No completed trades for this selection.",
                style={"color": COLORS["muted"], "fontStyle": "italic"},
            )

        # Format columns for display
        disp = trades.copy()
        disp["entry_date"]  = disp["entry_date"].dt.strftime("%Y-%m-%d")
        disp["exit_date"]   = disp["exit_date"].dt.strftime("%Y-%m-%d")
        disp["entry_price"] = disp["entry_price"].map("${:.2f}".format)
        disp["exit_price"]  = disp["exit_price"].map("${:.2f}".format)
        disp["return"]      = disp["return"].map("{:.2%}".format)
        disp.columns        = ["Entry", "Exit", "Entry $", "Exit $", "Return", "Days"]

        header_style = {
            "background":    "#1c2128",
            "color":         COLORS["muted"],
            "fontSize":      "11px",
            "textTransform": "uppercase",
            "letterSpacing": "1px",
            "padding":       "8px 12px",
            "border":        "none",
        }
        cell_style = {
            "padding":       "7px 12px",
            "border":        "none",
            "borderBottom":  f"1px solid {COLORS['grid']}",
            "fontSize":      "13px",
            "fontFamily":    "monospace",
        }

        def _return_color(ret_str):
            """Green-tinted row for wins, red-tinted for losses."""
            return "#0d2a1a" if float(ret_str.strip("%")) >= 0 else "#2a0d12"

        def _cell_color(col, val):
            """Highlight the Return column value."""
            if col != "Return":
                return COLORS["text"]
            return COLORS["gold"] if float(val.strip("%")) >= 0 else COLORS["red"]

        rows = [
            html.Tr(
                [html.Td(disp.iloc[i][c],
                         style={**cell_style, "color": _cell_color(c, disp.iloc[i][c])})
                 for c in disp.columns],
                style={"background": _return_color(disp.iloc[i]["Return"])},
            )
            for i in range(len(disp))
        ]

        return html.Div([
            html.P(
                f"{len(disp)} completed trades",
                style={"color": COLORS["muted"], "fontSize": "12px", "marginBottom": "8px"},
            ),
            html.Div(
                html.Table([
                    html.Thead(html.Tr([html.Th(c, style=header_style) for c in disp.columns])),
                    html.Tbody(rows),
                ], style={"width": "100%", "borderCollapse": "collapse"}),
                style={
                    "overflowY":     "auto",
                    "maxHeight":     "320px",
                    "background":    COLORS["card_bg"],
                    "borderRadius":  "8px",
                    "border":        f"1px solid {COLORS['border']}",
                },
            ),
        ])
