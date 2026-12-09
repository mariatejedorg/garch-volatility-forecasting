"""Dashboard HTML interactivo con Plotly: un único archivo autocontenido en
outputs/. Mismos tokens de color y helpers de layout que
proyecto-7-riesgo-credito-merton/src/dashboard.py, copiados literalmente
para dar continuidad visual entre proyectos del portfolio.
"""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"

BLUE = "#2a78d6"
GRAY = "#898781"
RED = "#e34948"
ORANGE = "#e3a648"

SURFACE = "#fcfcfb"
PAGE_PLANE = "#f9f9f7"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
BORDER = "rgba(11,11,11,0.10)"

FONT_FAMILY = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def _base_layout(title: str, **extra) -> dict:
    layout = dict(
        title=dict(text=title, font=dict(family=FONT_FAMILY, size=15, color=INK_PRIMARY)),
        font=dict(family=FONT_FAMILY, size=12, color=INK_SECONDARY),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        legend=dict(font=dict(color=INK_SECONDARY, size=11), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=50, r=30, t=50, b=40),
    )
    layout.update(extra)
    return layout


def _axis(**extra) -> dict:
    axis = dict(
        gridcolor=GRIDLINE,
        gridwidth=1,
        linecolor=BASELINE,
        tickfont=dict(color=INK_MUTED, size=11),
        title_font=dict(color=INK_SECONDARY, size=12),
        zeroline=False,
    )
    axis.update(extra)
    return axis


def _clustering_figure(returns: pd.Series, sigma2: np.ndarray) -> go.Figure:
    sigma = np.sqrt(sigma2)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=returns.index, y=returns.values * 100, mode="markers",
                              name="Retorno diario", marker=dict(color=BLUE, size=3, opacity=0.5)))
    fig.add_trace(go.Scatter(x=returns.index, y=sigma * 100, mode="lines", name="+ sigma_t (GARCH)",
                              line=dict(color=RED, width=1.5)))
    fig.add_trace(go.Scatter(x=returns.index, y=-sigma * 100, mode="lines", name="- sigma_t (GARCH)",
                              line=dict(color=RED, width=1.5)))

    fig.update_layout(
        **_base_layout(
            "Clustering de volatilidad: retornos vs. banda GARCH",
            xaxis=_axis(title="Fecha"),
            yaxis=_axis(title="Retorno diario (%)"),
            hovermode="x unified",
            hoverlabel=dict(bgcolor=SURFACE, font=dict(color=INK_PRIMARY, family=FONT_FAMILY)),
            height=450,
        )
    )
    return fig


def _comparison_figure(hist_vol: float, garch_vol: float, market_iv: float) -> go.Figure:
    labels = ["Histórica (21 sesiones)", "GARCH (pronóstico)", "Implícita (mercado)"]
    values = [hist_vol * 100, garch_vol * 100, market_iv * 100]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels, y=values, marker=dict(color=[GRAY, BLUE, ORANGE]),
        text=[f"{v:.1f}%" for v in values], textposition="outside",
    ))

    fig.update_layout(
        **_base_layout(
            "Tres formas de medir la volatilidad",
            xaxis=_axis(),
            yaxis=_axis(title="Volatilidad anualizada (%)"),
            height=350,
        )
    )
    return fig


def _stat_tile(label: str, value: str, sublabel: str) -> str:
    return f"""<div class="tile">
  <div class="tile-label">{label}</div>
  <div class="tile-value">{value}</div>
  <div class="tile-sublabel">{sublabel}</div>
</div>"""


def _kpi_tiles_html(ticker: str, omega: float, alpha: float, beta: float,
                     hist_vol: float, garch_vol: float, market_iv: float) -> str:
    tiles = [
        _stat_tile("Activo", ticker, "GARCH(1,1) por máxima verosimilitud"),
        _stat_tile("Persistencia (alpha+beta)", f"{alpha + beta:.3f}", f"alpha={alpha:.3f}, beta={beta:.3f}"),
        _stat_tile("Vol. histórica (21 sesiones)", f"{hist_vol * 100:.1f}%", "últimas 21 sesiones, anualizada"),
        _stat_tile("Vol. GARCH pronosticada", f"{garch_vol * 100:.1f}%", "30 días naturales = 21 sesiones"),
        _stat_tile("Vol. implícita (mercado)", f"{market_iv * 100:.1f}%", "IV ATM, Proyecto 6"),
    ]
    return '<div class="tiles">' + "".join(tiles) + "</div>"


def build_dashboard(
    ticker: str,
    returns: pd.Series,
    sigma2: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    hist_vol: float,
    garch_vol: float,
    market_iv: float,
) -> Path:
    clustering_html = pio.to_html(
        _clustering_figure(returns, sigma2), full_html=False, include_plotlyjs="cdn", config={"displaylogo": False}
    )
    comparison_html = pio.to_html(
        _comparison_figure(hist_vol, garch_vol, market_iv), full_html=False, include_plotlyjs=False, config={"displaylogo": False}
    )
    tiles_html = _kpi_tiles_html(ticker, omega, alpha, beta, hist_vol, garch_vol, market_iv)

    run_timestamp = datetime.now().strftime("%d/%m/%Y %H:%M")

    page = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Proyecto 8 — GARCH Volatility Forecasting</title>
<style>
  :root {{
    --surface: {SURFACE};
    --page-plane: {PAGE_PLANE};
    --ink-primary: {INK_PRIMARY};
    --ink-secondary: {INK_SECONDARY};
    --ink-muted: {INK_MUTED};
    --gridline: {GRIDLINE};
    --border: {BORDER};
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: {FONT_FAMILY};
    margin: 0;
    background: var(--page-plane);
    color: var(--ink-primary);
  }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 0 24px 64px; }}

  .hero {{
    background: linear-gradient(135deg, #123a2e 0%, #1baf7a 100%);
    color: #ffffff;
    padding: 48px 24px 40px;
    margin-bottom: 28px;
  }}
  .hero-inner {{ max-width: 1080px; margin: 0 auto; }}
  .hero h1 {{ font-size: 1.75rem; margin: 0 0 8px; font-weight: 700; }}
  .hero p {{ margin: 0; color: rgba(255,255,255,0.85); font-size: 0.95rem; }}
  .hero .meta {{ margin-top: 18px; font-size: 0.8rem; color: rgba(255,255,255,0.65); letter-spacing: 0.02em; }}

  .tiles {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 14px;
    margin: 0 0 28px;
  }}
  .tile {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
  }}
  .tile-label {{ font-size: 0.72rem; color: var(--ink-muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .tile-value {{
    font-size: 1.55rem; font-weight: 700; color: var(--ink-primary); margin: 6px 0 2px;
    overflow-wrap: break-word;
  }}
  .tile-sublabel {{ font-size: 0.8rem; color: var(--ink-secondary); }}

  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 22px;
  }}
  .card h2 {{ font-size: 1.05rem; margin: 0 0 16px; color: var(--ink-primary); font-weight: 600; }}

  footer {{ text-align: center; font-size: 0.78rem; color: var(--ink-muted); padding-top: 8px; }}
</style>
</head>
<body>

<div class="hero">
  <div class="hero-inner">
    <h1>GARCH Volatility Forecasting</h1>
    <p>La volatilidad de {ticker} medida de tres formas distintas: histórica, pronosticada (GARCH, estimado por máxima verosimilitud) e implícita de mercado.</p>
    <div class="meta">Datos en vivo vía yfinance · IV de mercado reutilizada del Proyecto 6 · Última ejecución: {run_timestamp}</div>
  </div>
</div>

<div class="wrap">

{tiles_html}

<div class="card">
  <h2>Clustering de volatilidad</h2>
  {clustering_html}
</div>

<div class="card">
  <h2>Comparación de las tres volatilidades</h2>
  {comparison_html}
</div>

<footer>Proyecto 8 · Roadmap Quant · Python (numpy, scipy, pandas, yfinance, Plotly)</footer>

</div>
</body>
</html>"""

    OUTPUTS_DIR.mkdir(exist_ok=True)
    out_path = OUTPUTS_DIR / "dashboard.html"
    out_path.write_text(page, encoding="utf-8")
    return out_path
