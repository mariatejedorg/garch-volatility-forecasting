"""Punto de entrada: descarga retornos reales, ajusta GARCH(1,1) por máxima
verosimilitud, pronostica la volatilidad a FORECAST_HORIZON_DAYS, la
compara contra la volatilidad histórica simple y la implícita de mercado
(reutilizando el Proyecto 6), y genera las visualizaciones.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.garch import FORECAST_HORIZON_DAYS, FORECAST_HORIZON_SESSIONS, TICKER, TRADING_DAYS_PER_YEAR

from dashboard import build_dashboard
from data import get_returns, save_snapshot, get_prices
from garch import conditional_variance, fit_garch, forecast_annualized_volatility
from market_iv import get_market_iv
from visualize import plot_volatility_clustering, plot_volatility_comparison


def main() -> None:
    returns = get_returns()
    save_snapshot(get_prices())

    print("=== Datos descargados ===")
    print(f"Ticker: {TICKER} | Observaciones: {len(returns)}")

    omega, alpha, beta = fit_garch(returns)
    mu = returns.mean()
    eps = (returns - mu).to_numpy()
    sigma2 = conditional_variance(eps, omega, alpha, beta)

    print("\n=== GARCH(1,1) ajustado por máxima verosimilitud ===")
    print(f"omega = {omega:.3e} | alpha = {alpha:.4f} | beta = {beta:.4f}")
    print(f"Persistencia (alpha+beta): {alpha + beta:.4f} (< 1 => proceso estacionario)")

    # El GARCH avanza por sesiones: 30 días naturales (el vencimiento de la IV) son 21 sesiones.
    hist_vol = float(returns.tail(FORECAST_HORIZON_SESSIONS).std() * np.sqrt(TRADING_DAYS_PER_YEAR))
    garch_vol = forecast_annualized_volatility(returns, omega, alpha, beta, FORECAST_HORIZON_SESSIONS)

    print(
        f"\n=== Comparación de volatilidades (horizonte {FORECAST_HORIZON_DAYS} días naturales"
        f" = {FORECAST_HORIZON_SESSIONS} sesiones) ==="
    )
    print(f"Histórica ({FORECAST_HORIZON_SESSIONS} sesiones, anualizada): {hist_vol:.2%}")
    print(f"GARCH pronosticada (anualizada): {garch_vol:.2%}")

    try:
        market_iv, expiration = get_market_iv()
        print(f"Implícita de mercado (ATM, vencimiento {expiration}): {market_iv:.2%}")
    except Exception as exc:
        print(f"No se pudo obtener la IV de mercado ({exc}); se usa 0 en la comparación.")
        market_iv = 0.0

    plot_volatility_clustering(returns, sigma2, TICKER)
    plot_volatility_comparison(hist_vol, garch_vol, market_iv, TICKER)
    dashboard_path = build_dashboard(TICKER, returns, sigma2, omega, alpha, beta, hist_vol, garch_vol, market_iv)

    print(f"\nGráficos guardados en outputs/ (dashboard interactivo: {dashboard_path})")


if __name__ == "__main__":
    main()
