"""Obtiene la volatilidad implícita de mercado (ATM, vencimiento más cercano
al horizonte del pronóstico GARCH) reutilizando en vivo el motor de
volatilidad implícita construido en el Proyecto 6, sin duplicarlo.
"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.garch import FORECAST_HORIZON_DAYS, TICKER


_PROYECTO6_SRC = Path(__file__).resolve().parents[2] / "proyecto-6-opciones-volatilidad-implicita" / "src"


def _load_from_proyecto6(module_filename: str, module_alias: str):
    """Carga un módulo del Proyecto 6 por ruta de archivo, sin contaminar
    sys.path ni sys.modules con su paquete "config" -- mismo mecanismo (y
    mismo motivo) ya construido en
    proyecto-6-opciones-volatilidad-implicita/src/monte_carlo_check.py y
    reutilizado en proyecto-7-riesgo-credito-merton/src/merton.py.

    Detalle adicional necesario aquí: implied_vol.py hace internamente
    "from black_scholes import ..." (un import de nivel superior, no
    relativo), que solo funciona si la carpeta src/ del Proyecto 6 está en
    sys.path -- normalmente lo está sin más cuando ese script se ejecuta
    directamente, pero no cuando se carga por ruta desde otro proyecto como
    aquí. Se añade temporalmente esa carpeta a sys.path (al principio, no al
    final, para que se resuelva antes) y se retira después.
    """
    module_path = _PROYECTO6_SRC / module_filename

    saved_config_modules = {
        name: mod for name, mod in sys.modules.items()
        if name == "config" or name.startswith("config.")
    }
    for name in saved_config_modules:
        del sys.modules[name]

    sys.path.insert(0, str(_PROYECTO6_SRC))
    try:
        spec = importlib.util.spec_from_file_location(module_alias, module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(_PROYECTO6_SRC))
        for name in [n for n in sys.modules if n == "config" or n.startswith("config.")]:
            del sys.modules[name]
        sys.modules.update(saved_config_modules)

    return module


_bs = _load_from_proyecto6("black_scholes.py", "proyecto6_black_scholes")
_data6 = _load_from_proyecto6("data.py", "proyecto6_data")
_iv = _load_from_proyecto6("implied_vol.py", "proyecto6_implied_vol")


def get_market_iv(ticker: str = TICKER, horizon_days: int = FORECAST_HORIZON_DAYS,
                   risk_free_rate: float = 0.045) -> tuple[float, str]:
    """Descarga la cadena de opciones real de `ticker`, elige el vencimiento
    más cercano a `horizon_days`, y devuelve la volatilidad implícita del
    contrato call más próximo al dinero (ATM, y OTM: strike >= spot, mismo
    motivo que en el Proyecto 6 -- evitar el sesgo de ejercicio anticipado
    americano de los ITM) para ese vencimiento.

    A diferencia del Proyecto 6 (que construye una sonrisa/superficie
    completa y por eso filtra agresivamente por interés abierto para que
    cada punto sea fiable), aquí solo hace falta UN contrato representativo.
    No se reutiliza clean_chain(): su filtro de interés abierto >= 10 puede
    dejar la cadena vacía en un snapshot en el que la mayoría de contratos
    todavía no tienen interés abierto actualizado (frecuente fuera de
    horario de mercado) -- se implementa aquí una selección más ligera,
    con el mismo criterio de precio (punto medio bid-ask, o lastPrice si no
    hay cotización activa) pero sin ese filtro de liquidez.

    Devuelve (iv, expiration) para poder mostrar a qué vencimiento
    corresponde exactamente la cifra.
    """
    spot = _data6.get_spot_price(ticker)
    chain = _data6.get_option_chain(ticker)

    expiration_date = chain["expiration"].apply(lambda e: pd.Timestamp(e).date())
    today = pd.Timestamp.today().date()
    chain = chain.assign(T_years=[(d - today).days / 365 for d in expiration_date])
    chain = chain[chain["T_years"] > 0]

    target_years = horizon_days / 365
    distances = (chain["T_years"] - target_years).abs()
    closest_expiration = chain.loc[distances.idxmin(), "expiration"]

    calls = chain[(chain["expiration"] == closest_expiration) & (chain["option_type"] == "call")
                  & (chain["strike"] >= spot)].sort_values("strike")
    if calls.empty:
        calls = chain[(chain["expiration"] == closest_expiration) & (chain["option_type"] == "call")]
    atm_row = calls.loc[(calls["strike"] - spot).abs().idxmin()]

    has_quote = atm_row["bid"] > 0 and atm_row["ask"] > 0
    market_price = (atm_row["bid"] + atm_row["ask"]) / 2 if has_quote else atm_row["lastPrice"]

    iv = _iv.implied_volatility(
        market_price=market_price, S=spot, K=atm_row["strike"],
        T=atm_row["T_years"], r=risk_free_rate, option_type="call",
    )
    return float(iv), str(closest_expiration)


if __name__ == "__main__":
    iv, expiration = get_market_iv()
    print(f"IV ATM ({TICKER}, vencimiento {expiration}): {iv:.2%}")
