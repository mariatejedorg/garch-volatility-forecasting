"""Descarga de precios históricos y cálculo de retornos log diarios."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.garch import HISTORICAL_PERIOD, TICKER

# Mismo mecanismo que en los Proyectos 1-7: si un antivirus que inspecciona
# tráfico HTTPS (p. ej. Norton) rompe la verificación por defecto de yfinance,
# se usa un bundle de certificados local si existe.
_CUSTOM_CA_BUNDLE = Path(__file__).resolve().parent.parent / ".certs" / "cacert.pem"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _build_session():
    if not _CUSTOM_CA_BUNDLE.exists():
        return None
    from curl_cffi import requests as curl_requests

    return curl_requests.Session(impersonate="chrome", verify=str(_CUSTOM_CA_BUNDLE))


def get_prices(ticker: str = TICKER, period: str = HISTORICAL_PERIOD) -> pd.Series:
    """Precio de cierre ajustado diario."""
    yf_ticker = yf.Ticker(ticker, session=_build_session())
    prices = yf_ticker.history(period=period, auto_adjust=True)["Close"]
    return prices.dropna()


def get_returns(ticker: str = TICKER, period: str = HISTORICAL_PERIOD) -> pd.Series:
    """Retornos logarítmicos diarios: log(P_t / P_t-1). Es la serie sobre la
    que se ajusta el modelo GARCH -- eps_t en la notación del README."""
    prices = get_prices(ticker, period)
    return np.log(prices / prices.shift(1)).dropna()


def save_snapshot(prices: pd.Series, ticker: str = TICKER) -> Path:
    """Vuelca el histórico de precios a data/ como registro de la ejecución
    (no como caché de lectura)."""
    DATA_DIR.mkdir(exist_ok=True)
    out_path = DATA_DIR / f"prices_{ticker}.csv"
    prices.to_frame(name="close").to_csv(out_path)
    return out_path


if __name__ == "__main__":
    returns = get_returns()
    print(f"Retornos descargados: {len(returns)} observaciones")
    print(f"Volatilidad histórica anualizada (todo el periodo): {returns.std() * (252 ** 0.5):.2%}")
    print(returns.tail())
