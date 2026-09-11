"""Visualizaciones estáticas: retornos diarios con la banda de volatilidad
condicional GARCH superpuesta (visualiza el clustering), y una comparación
de barras entre las tres volatilidades anualizadas."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"


def plot_volatility_clustering(returns: pd.Series, sigma2: np.ndarray, ticker: str) -> None:
    """Retornos diarios (puntos) con la banda +/- sigma_t (línea GARCH)
    superpuesta: los tramos donde la banda se ensancha son los periodos de
    alta volatilidad que el modelo identifica -- el clustering."""
    sigma = np.sqrt(sigma2)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(returns.index, returns.values * 100, color="tab:blue", linewidth=0.6, alpha=0.6, label="Retorno diario")
    ax.plot(returns.index, sigma * 100, color="tab:red", linewidth=1.3, label="+ sigma_t (GARCH)")
    ax.plot(returns.index, -sigma * 100, color="tab:red", linewidth=1.3, label="- sigma_t (GARCH)")

    ax.set_title(f"Clustering de volatilidad — {ticker} (retornos diarios vs. banda GARCH)")
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Retorno diario (%)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    OUTPUTS_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUTS_DIR / "volatility_clustering.png", dpi=150)
    plt.close(fig)


def plot_volatility_comparison(hist_vol: float, garch_vol: float, market_iv: float, ticker: str) -> None:
    """Barras comparando las tres estimaciones de volatilidad anualizada
    para el mismo horizonte: histórica simple, pronosticada (GARCH) e
    implícita de mercado (Proyecto 6)."""
    fig, ax = plt.subplots(figsize=(9, 5))

    labels = ["Histórica\n(rolling 30d)", "GARCH\n(pronóstico)", "Implícita\n(mercado)"]
    values = [hist_vol * 100, garch_vol * 100, market_iv * 100]
    colors = ["tab:gray", "tab:blue", "tab:orange"]

    bars = ax.bar(labels, values, color=colors)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.02,
                f"{value:.1f}%", ha="center")

    ax.set_title(f"Tres formas de medir la volatilidad — {ticker}")
    ax.set_ylabel("Volatilidad anualizada (%)")
    ax.set_ylim(0, max(values) * 1.25)
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    OUTPUTS_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUTS_DIR / "volatility_comparison.png", dpi=150)
    plt.close(fig)
