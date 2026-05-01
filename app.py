"""
app.py
------
Defines the visual layout of the dashboard — what goes where.

There is NO computation or business logic here.
To add a new component:
    1. Add the html/dcc element below in the right spot.
    2. Give it an id (e.g., id="my-new-chart").
    3. Wire it up in callbacks.py.
"""

from dash import dcc, html
import dash_bootstrap_components as dbc

from data import TICKERS
from analysis import SMALL_WINDOWS, LARGE_WINDOWS

# ── Theme colors ───────────────────────────────────────────────────────────────
# Change these to restyle the whole dashboard.

COLORS = {
    "bg":       "#0d1117",
    "card_bg":  "#161b22",
    "border":   "#30363d",
    "accent":   "#00e5ff",
    "gold":     "#ffd600",
    "red":      "#ff3d57",
    "text":     "#9ea4a8",
    "muted":    "#8b949e",
    "grid":     "#21262d",
}

# ── Reusable component builders ───────────────────────────────────────────────

def _card(children, extra_style=None):
    """A styled card container."""
    style = {
        "background":    COLORS["card_bg"],
        "border":        f"1px solid {COLORS['border']}",
        "borderRadius":  "8px",
        "padding":       "16px 20px",
    }
    if extra_style:
        style.update(extra_style)
    return html.Div(children, style=style)


def _label(text):
    """Small muted label above a dropdown."""
    return html.Label(text, style={
        "color":         COLORS["muted"],
        "fontSize":      "11px",
        "textTransform": "uppercase",
        "letterSpacing": "1px",
        "marginBottom":  "4px",
        "display":       "block",
    })


def _metric_card(label, component_id):
    """One metric display card (label + big number)."""
    return dbc.Col(
        _card([
            html.P(label, style={
                "color":         COLORS["muted"],
                "fontSize":      "11px",
                "marginBottom":  "4px",
                "textTransform": "uppercase",
                "letterSpacing": "1px",
            }),
            html.H4("—", id=component_id, style={
                "color":      COLORS["accent"],
                "fontFamily": "monospace",
                "fontWeight": "700",
                "margin":     0,
            }),
        ]),
        xs=6, md=4, lg=2, className="mb-3"
    )


def _dropdown(component_id, options, default_value):
    """Styled dropdown."""
    return dcc.Dropdown(
        id=component_id,
        options=options,
        value=default_value,
        clearable=False,
        style={
            "background": COLORS["card_bg"],
            "color":      COLORS["text"],
            "border":     f"1px solid {COLORS['border']}",
        },
    )


# ── Layout ────────────────────────────────────────────────────────────────────

def create_layout():
    """
    Build and return the full app layout.
    Called once at startup from main.py.
    """

    # Dropdown option lists
    ticker_options  = [{"label": t,           "value": t} for t in TICKERS]
    small_options   = [{"label": f"SMA {n}",  "value": n} for n in SMALL_WINDOWS]
    large_options   = [{"label": f"SMA {n}",  "value": n} for n in LARGE_WINDOWS]

    return dbc.Container([

        # ── Header ────────────────────────────────────────────────────────────
        dbc.Row(dbc.Col(html.Div([
            html.H2("⚡ SMA Crossover Backtest", style={
                "color":        COLORS["accent"],
                "fontFamily":   "monospace",
                "fontWeight":   "800",
                "letterSpacing":"-1px",
                "marginBottom": "4px",
            }),
            html.P(
                "Golden & death cross strategy explorer",
                style={"color": COLORS["muted"], "fontSize": "13px", "margin": 0}
            ),
        ]), width=12), className="mb-4 mt-3"),

        # ── Filter controls ───────────────────────────────────────────────────
        dbc.Row([
            dbc.Col([
                _label("Ticker"),
                _dropdown("ticker-dropdown", ticker_options, "SPY"),
            ], xs=12, md=3, className="mb-3"),

            dbc.Col([
                _label("Fast SMA"),
                _dropdown("sma-small-dropdown", small_options, 50),
            ], xs=12, md=3, className="mb-3"),

            dbc.Col([
                _label("Slow SMA"),
                _dropdown("sma-large-dropdown", large_options, 200),
            ], xs=12, md=3, className="mb-3"),

            dbc.Col([
                _label("Period"),
                _dropdown("regime-dropdown", [], None),   # options filled by callback
            ], xs=12, md=3, className="mb-3"),
        ], className="mb-2"),

        # ── Metric cards ──────────────────────────────────────────────────────
        dbc.Row([
            _metric_card("Total Return", "m-total-return"),
            _metric_card("Ann. Return",  "m-ann-return"),
            _metric_card("Max Drawdown", "m-max-dd"),
            _metric_card("Win Rate",     "m-win-rate"),
            _metric_card("Trade Sharpe", "m-sharpe"),
            _metric_card("# Trades",     "m-num-trades"),
        ], className="mb-3"),

        # ── Price chart (regime view) ─────────────────────────────────────────
        dbc.Row(dbc.Col(
            dcc.Graph(
                id="price-chart",
                config={"displayModeBar": True},
                style={"height": "520px"},
            ),
            width=12,
        ), className="mb-3"),

        # ── Equity curve (full history) ───────────────────────────────────────
        dbc.Row(dbc.Col(
            dcc.Graph(
                id="equity-chart",
                config={"displayModeBar": True},
                style={"height": "280px"},
            ),
            width=12,
        ), className="mb-3"),

        # ── Trades table ──────────────────────────────────────────────────────
        dbc.Row(dbc.Col(
            html.Div(id="trades-table"),
            width=12,
        ), className="mb-5"),

    ], fluid=True, style={"backgroundColor": COLORS["bg"], "minHeight": "100vh", "color": COLORS["text"]})
