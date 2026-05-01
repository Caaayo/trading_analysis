from dash import Dash
import dash_bootstrap_components as dbc

from data import load_data
from analysis import compute_smas, compute_crossovers
from app import create_layout
from callbacks import register_callbacks


def main():
    # ── Create Dash app ─────────────────────────────
    app = Dash(
        __name__,
        external_stylesheets=[dbc.themes.DARKLY],
    )

    # ── Load data ───────────────────────────────────
    df, regimes = load_data()

    # ── Precompute analysis ─────────────────────────
    smas = compute_smas(df)
    crossovers = compute_crossovers(df, smas)

    # ── Set layout ──────────────────────────────────
    app.layout = create_layout()

    # ── Register callbacks ──────────────────────────
    register_callbacks(app, df, regimes, smas, crossovers)

    # ── Run app ─────────────────────────────────────
    app.run(debug=True)


if __name__ == "__main__":
    main()
