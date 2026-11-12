"""Tests de `market_iv.py` (con la descarga sustituida por una cadena sintética) y prueba de
humo de gráficos y dashboard.

`market_iv` reutiliza el motor de volatilidad implícita del proyecto 6 cargándolo por ruta.
Si esa carpeta hermana no existe (CI de este repositorio por separado), se omiten.
"""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

if not (Path(__file__).resolve().parents[2] / "proyecto-6-opciones-volatilidad-implicita" / "src" / "data.py").is_file():
    pytest.skip("requiere la carpeta hermana del proyecto 6", allow_module_level=True)

import dashboard  # noqa: E402
import market_iv  # noqa: E402
import visualize  # noqa: E402

SPOT, R = 100.0, 0.045


def _chain(vol_by_days: dict[int, float]) -> pd.DataFrame:
    """Cadena de calls valorada con Black-Scholes a una volatilidad conocida por vencimiento."""
    rows = []
    for days, sigma in vol_by_days.items():
        for strike in (90.0, 100.0, 102.0, 110.0):
            price = market_iv._bs.bs_price(SPOT, strike, days / 365, R, sigma, "call")
            rows.append(
                dict(
                    option_type="call", strike=strike, bid=price - 0.01, ask=price + 0.01, lastPrice=price * 2,
                    expiration=(date.today() + timedelta(days=days)).isoformat(),
                )
            )
    return pd.DataFrame(rows)


@pytest.fixture
def fake_market(monkeypatch):
    def install(chain: pd.DataFrame) -> None:
        monkeypatch.setattr(market_iv._data6, "get_spot_price", lambda ticker: SPOT)
        monkeypatch.setattr(market_iv._data6, "get_option_chain", lambda ticker: chain)

    return install


def test_market_iv_is_the_volatility_of_the_nearest_expiry_at_the_money_call(fake_market):
    fake_market(_chain({10: 0.50, 28: 0.22, 90: 0.35}))

    iv, expiration = market_iv.get_market_iv("TEST", horizon_days=30, risk_free_rate=R)

    # El vencimiento a 28 días es el más cercano a 30; su call ATM (strike 100) cotiza al 22%.
    assert expiration == (date.today() + timedelta(days=28)).isoformat()
    assert iv == pytest.approx(0.22, abs=2e-3)


def test_market_iv_follows_the_requested_horizon(fake_market):
    fake_market(_chain({10: 0.50, 28: 0.22, 90: 0.35}))

    iv, _ = market_iv.get_market_iv("TEST", horizon_days=85, risk_free_rate=R)

    assert iv == pytest.approx(0.35, abs=2e-3)


def test_without_a_two_sided_quote_the_last_price_is_used(fake_market):
    chain = _chain({28: 0.22})
    chain[["bid", "ask"]] = 0.0
    chain["lastPrice"] = [market_iv._bs.bs_price(SPOT, k, 28 / 365, R, 0.40, "call") for k in chain["strike"]]
    fake_market(chain)

    iv, _ = market_iv.get_market_iv("TEST", horizon_days=30, risk_free_rate=R)

    assert iv == pytest.approx(0.40, abs=2e-3)


# -------------------------------------------------------------- humo
def test_charts_and_dashboard_are_written_to_a_temporary_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(visualize, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(dashboard, "OUTPUTS_DIR", tmp_path)
    rng = np.random.default_rng(4)
    returns = pd.Series(rng.normal(0, 0.012, size=300), index=pd.bdate_range("2023-01-02", periods=300))
    sigma2 = np.full(300, 0.012**2)

    visualize.plot_volatility_clustering(returns, sigma2, "TEST")
    visualize.plot_volatility_comparison(0.19, 0.21, 0.24, "TEST")
    path = dashboard.build_dashboard("TEST", returns, sigma2, 2e-6, 0.1, 0.85, 0.19, 0.21, 0.24)

    assert len(list(tmp_path.glob("*.png"))) == 2
    assert path.read_text(encoding="utf-8").lstrip().lower().startswith("<!doctype html>")
