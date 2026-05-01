import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import date
import numpy as np

import dash
from dash import dcc, html, Input, Output, callback
import dash_bootstrap_components as dbc

# ─────────────────────────────────────────────
# DATA & COMPUTATION  (same logic as your script)
# ─────────────────────────────────────────────

tickers = ["MU", "AMD", "SPY"]
start_year = 2000
today = date.today()
end_year = today.year

df = yf.download(tickers, start=f"{start_year}-01-01", end=today, progress=False)
df.index = pd.to_datetime(df.index)

period_length = 4
regimes = {}
for year in range(start_year, end_year + 1, period_length):
    start_date = f"{year}-01-01"
    end_date = f"{year + period_length - 1}-12-31"
    if (year + period_length - 1) >= end_year:
        end_date = today
    label = f"{year}–{min(year + period_length - 1, end_year)}"
    regimes[label] = df.loc[start_date:end_date]

small_windows = [20, 50, 75]
large_windows = [100, 150, 200]
all_windows = small_windows + large_windows

smas = {N: df["Close"].rolling(window=N, min_periods=N).mean() for N in all_windows}

crossovers = {}
for ticker in tickers:
    crossovers[ticker] = {}
    for Ns in small_windows:
        for Nl in large_windows:
            diff = smas[Ns][ticker] - smas[Nl][ticker]
            sign_state = pd.Series(np.where(diff > 0, 1, -1), index=diff.index)
            crossovers[ticker][(Ns, Nl)] = sign_state.diff()


def build_trades(ticker, Ns, Nl):
    price_series = df["Close"][ticker]
    events = crossovers[ticker][(Ns, Nl)]
    golden_dates = events[events == 2].index
    death_dates = events[events == -2].index

    crossover_events = []
    for d in golden_dates:
        crossover_events.append({"date": d, "signal": "golden", "price": price_series.loc[d]})
    for d in death_dates:
        crossover_events.append({"date": d, "signal": "death",  "price": price_series.loc[d]})

    if not crossover_events:
        return pd.DataFrame()

    cdf = pd.DataFrame(crossover_events).sort_values("date").reset_index(drop=True)

    trades = []
    in_trade = False
    entry_date = entry_price = None
    for _, row in cdf.iterrows():
        if row["signal"] == "golden" and not in_trade:
            entry_date, entry_price, in_trade = row["date"], row["price"], True
        elif row["signal"] == "death" and in_trade:
            trades.append({
                "entry_date": entry_date, "exit_date": row["date"],
                "entry_price": entry_price, "exit_price": row["price"],
                "return": (row["price"] / entry_price) - 1,
                "duration_days": (row["date"] - entry_date).days,
            })
            in_trade = False
    return pd.DataFrame(trades)


def compute_metrics(trades):
    if trades.empty:
        return {}
    r = trades["return"].values
    eq = np.cumprod(1 + r)
    total_ret = eq[-1] - 1
    total_days = trades["duration_days"].sum()
    years = total_days / 365
    ann_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else np.nan
    running_max = np.maximum.accumulate(eq)
    max_dd = ((eq - running_max) / running_max).min()
    win_rate = (r > 0).mean()
    mean_r, std_r = r.mean(), r.std(ddof=1)
    trades_per_year = len(r) / years if years > 0 else np.nan
    sharpe = (mean_r / std_r) * np.sqrt(trades_per_year) if std_r > 0 else np.nan
    return {
        "Total Return": f"{total_ret:.1%}",
        "Ann. Return":  f"{ann_ret:.1%}",
        "Max Drawdown": f"{max_dd:.1%}",
        "Win Rate":     f"{win_rate:.1%}",
        "Trade Sharpe": f"{sharpe:.2f}",
        "# Trades":     str(len(r)),
    }


# ─────────────────────────────────────────────
# DASH APP
# ─────────────────────────────────────────────

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.CYBORG],
    title="SMA Crossover Dashboard",
)

ACCENT    = "#00e5ff"
GOLD      = "#ffd600"
RED_CROSS = "#ff3d57"
BG        = "#0d1117"
CARD_BG   = "#161b22"
TEXT      = "#e6edf3"
MUTED     = "#8b949e"

card_style = {
    "background": CARD_BG,
    "border": f"1px solid #30363d",
    "borderRadius": "8px",
    "padding": "16px 20px",
}

metric_card = lambda label, val_id: dbc.Col(
    html.Div([
        html.P(label, style={"color": MUTED, "fontSize": "11px", "marginBottom": "4px",
                             "textTransform": "uppercase", "letterSpacing": "1px"}),
        html.H4("—", id=val_id, style={"color": ACCENT, "fontFamily": "monospace",
                                        "fontWeight": "700", "margin": 0}),
    ], style=card_style),
    xs=6, md=4, lg=2, className="mb-3"
)

app.layout = dbc.Container([

    # ── Header ──
    dbc.Row(dbc.Col(html.Div([
        html.H2("⚡ SMA Crossover Backtest", style={
            "color": ACCENT, "fontFamily": "monospace",
            "fontWeight": "800", "letterSpacing": "-1px", "marginBottom": "4px",
        }),
        html.P("Golden & death cross strategy explorer · fully interactive",
               style={"color": MUTED, "fontSize": "13px", "margin": 0}),
    ]), width=12), className="mb-4 mt-3"),

    # ── Controls ──
    dbc.Row([
        dbc.Col([
            html.Label("Ticker", style={"color": MUTED, "fontSize": "12px"}),
            dcc.Dropdown(
                id="ticker-dropdown",
                options=[{"label": t, "value": t} for t in tickers],
                value="SPY",
                clearable=False,
                style={"background": CARD_BG, "color": TEXT, "border": "1px solid #30363d"},
            ),
        ], xs=12, md=3, className="mb-3"),

        dbc.Col([
            html.Label("Fast SMA (small)", style={"color": MUTED, "fontSize": "12px"}),
            dcc.Dropdown(
                id="sma-small-dropdown",
                options=[{"label": f"SMA {n}", "value": n} for n in small_windows],
                value=50,
                clearable=False,
                style={"background": CARD_BG, "color": TEXT, "border": "1px solid #30363d"},
            ),
        ], xs=12, md=3, className="mb-3"),

        dbc.Col([
            html.Label("Slow SMA (large)", style={"color": MUTED, "fontSize": "12px"}),
            dcc.Dropdown(
                id="sma-large-dropdown",
                options=[{"label": f"SMA {n}", "value": n} for n in large_windows],
                value=200,
                clearable=False,
                style={"background": CARD_BG, "color": TEXT, "border": "1px solid #30363d"},
            ),
        ], xs=12, md=3, className="mb-3"),

        dbc.Col([
            html.Label("Period", style={"color": MUTED, "fontSize": "12px"}),
            dcc.Dropdown(
                id="regime-dropdown",
                options=[{"label": lbl, "value": lbl} for lbl in regimes.keys()],
                value=list(regimes.keys())[-1],
                clearable=False,
                style={"background": CARD_BG, "color": TEXT, "border": "1px solid #30363d"},
            ),
        ], xs=12, md=3, className="mb-3"),
    ], className="mb-2"),

    # ── Metric Cards ──
    dbc.Row([
        metric_card("Total Return",  "m-total-return"),
        metric_card("Ann. Return",   "m-ann-return"),
        metric_card("Max Drawdown",  "m-max-dd"),
        metric_card("Win Rate",      "m-win-rate"),
        metric_card("Trade Sharpe",  "m-sharpe"),
        metric_card("# Trades",      "m-num-trades"),
    ], className="mb-3"),

    # ── Main Chart ──
    dbc.Row(dbc.Col(
        dcc.Graph(id="main-chart", config={"displayModeBar": True}, style={"height": "520px"}),
        width=12
    ), className="mb-3"),

    # ── Equity Curve (full history) ──
    dbc.Row(dbc.Col(
        dcc.Graph(id="equity-chart", config={"displayModeBar": True}, style={"height": "280px"}),
        width=12
    ), className="mb-3"),

    # ── Trades Table ──
    dbc.Row(dbc.Col(html.Div(id="trades-table"), width=12), className="mb-4"),

], fluid=True, style={"backgroundColor": BG, "minHeight": "100vh", "color": TEXT})


# ─────────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────────

@app.callback(
    Output("m-total-return",  "children"),
    Output("m-ann-return",    "children"),
    Output("m-max-dd",        "children"),
    Output("m-win-rate",      "children"),
    Output("m-sharpe",        "children"),
    Output("m-num-trades",    "children"),
    Output("main-chart",      "figure"),
    Output("equity-chart",    "figure"),
    Output("trades-table",    "children"),
    Input("ticker-dropdown",    "value"),
    Input("sma-small-dropdown", "value"),
    Input("sma-large-dropdown", "value"),
    Input("regime-dropdown",    "value"),
)
def update_dashboard(ticker, Ns, Nl, regime_label):
    trades   = build_trades(ticker, Ns, Nl)
    metrics  = compute_metrics(trades)

    regime_df  = regimes[regime_label]
    regime_idx = regime_df.index

    price   = regime_df["Close"][ticker]
    sma_s   = smas[Ns].loc[regime_idx][ticker]
    sma_l   = smas[Nl].loc[regime_idx][ticker]
    events  = crossovers[ticker][(Ns, Nl)].loc[regime_idx]
    golden  = events[events ==  2].index
    death   = events[events == -2].index

    # ── Main price chart ──
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    layout_common = dict(paper_bgcolor=BG, plot_bgcolor=BG, font_color=TEXT,
                         margin=dict(t=40, b=20, l=10, r=10))

    fig.add_trace(go.Scatter(x=price.index, y=price, mode="lines",
                             name="Close", line=dict(color=TEXT, width=1.5)))
    fig.add_trace(go.Scatter(x=sma_s.index, y=sma_s, mode="lines",
                             name=f"SMA {Ns}", line=dict(color="#4fc3f7", dash="dash", width=1.2)))
    fig.add_trace(go.Scatter(x=sma_l.index, y=sma_l, mode="lines",
                             name=f"SMA {Nl}", line=dict(color="#f48fb1", dash="dash", width=1.2)))
    fig.add_trace(go.Scatter(x=golden, y=price.loc[golden], mode="markers",
                             marker=dict(symbol="triangle-up", size=11, color=GOLD),
                             name="Golden Cross"))
    fig.add_trace(go.Scatter(x=death, y=price.loc[death], mode="markers",
                             marker=dict(symbol="triangle-down", size=11, color=RED_CROSS),
                             name="Death Cross"))

    # Overlay equity curve (regime slice) on secondary axis
    if not trades.empty:
        eq_all = np.cumprod(1 + trades["return"].values)
        eq_df  = pd.DataFrame({"date": trades["exit_date"], "equity": eq_all})
        eq_regime = eq_df[eq_df["date"].isin(regime_idx)]
        if not eq_regime.empty:
            fig.add_trace(
                go.Scatter(x=eq_regime["date"], y=eq_regime["equity"],
                           mode="lines", name="Equity",
                           line=dict(color=ACCENT, width=2.5)),
                secondary_y=True
            )

    fig.update_layout(
        title=dict(text=f"{ticker} · SMA {Ns}/{Nl} · {regime_label}",
                   font=dict(size=14, color=ACCENT)),
        **layout_common,
        legend=dict(bgcolor="rgba(0,0,0,0)", font_color=TEXT),
        xaxis=dict(gridcolor="#21262d", showgrid=True),
        yaxis=dict(gridcolor="#21262d"),
    )
    fig.update_yaxes(title_text="Price ($)",         secondary_y=False,
                     gridcolor="#21262d", zerolinecolor="#21262d")
    fig.update_yaxes(title_text="Equity ($1 start)", secondary_y=True,
                     gridcolor="rgba(0,0,0,0)")

    # ── Full-history equity chart ──
    fig_eq = go.Figure()
    fig_eq.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, font_color=TEXT,
                         margin=dict(t=30, b=20, l=10, r=10),
                         title=dict(text="Equity Curve — full history",
                                    font=dict(size=13, color=ACCENT)),
                         xaxis=dict(gridcolor="#21262d"),
                         yaxis=dict(gridcolor="#21262d", zerolinecolor="#21262d"))
    if not trades.empty:
        eq_all = np.cumprod(1 + trades["return"].values)
        fig_eq.add_trace(go.Scatter(
            x=trades["exit_date"], y=eq_all, mode="lines",
            name="Equity", fill="tozeroy",
            line=dict(color=ACCENT, width=2),
            fillcolor="rgba(0,229,255,0.08)",
        ))
        fig_eq.add_hline(y=1, line_dash="dot", line_color=MUTED, opacity=0.5)

    # ── Trades table ──
    if trades.empty:
        table = html.P("No completed trades for this selection.",
                       style={"color": MUTED, "fontStyle": "italic"})
    else:
        disp = trades.copy()
        disp["entry_date"] = disp["entry_date"].dt.strftime("%Y-%m-%d")
        disp["exit_date"]  = disp["exit_date"].dt.strftime("%Y-%m-%d")
        disp["entry_price"] = disp["entry_price"].map("${:.2f}".format)
        disp["exit_price"]  = disp["exit_price"].map("${:.2f}".format)
        disp["return"]      = disp["return"].map("{:.2%}".format)
        disp.columns = ["Entry", "Exit", "Entry $", "Exit $", "Return", "Days"]

        header_style = {"background": "#1c2128", "color": MUTED,
                        "fontSize": "11px", "textTransform": "uppercase",
                        "letterSpacing": "1px", "padding": "8px 12px", "border": "none"}
        cell_style   = {"padding": "7px 12px", "border": "none",
                        "borderBottom": "1px solid #21262d", "fontSize": "13px",
                        "fontFamily": "monospace"}

        def row_color(ret_str):
            val = float(ret_str.strip("%")) / 100
            return "#0d2a1a" if val >= 0 else "#2a0d12"

        table = html.Div([
            html.P(f"{len(disp)} completed trades",
                   style={"color": MUTED, "fontSize": "12px", "marginBottom": "8px"}),
            html.Div(html.Table([
                html.Thead(html.Tr([html.Th(c, style=header_style) for c in disp.columns])),
                html.Tbody([
                    html.Tr(
                        [html.Td(disp.iloc[i][c], style={**cell_style,
                            "color": GOLD if c == "Return" and float(disp.iloc[i]["Return"].strip("%")) >= 0
                                    else RED_CROSS if c == "Return" else TEXT})
                         for c in disp.columns],
                        style={"background": row_color(disp.iloc[i]["Return"])}
                    )
                    for i in range(len(disp))
                ])
            ], style={"width": "100%", "borderCollapse": "collapse"}),
            style={"overflowY": "auto", "maxHeight": "320px",
                   "background": CARD_BG, "borderRadius": "8px",
                   "border": "1px solid #30363d"}),
        ])

    m = metrics
    return (
        m.get("Total Return",  "—"),
        m.get("Ann. Return",   "—"),
        m.get("Max Drawdown",  "—"),
        m.get("Win Rate",      "—"),
        m.get("Trade Sharpe",  "—"),
        m.get("# Trades",      "—"),
        fig, fig_eq, table,
    )


if __name__ == "__main__":
    app.run(debug=True)
