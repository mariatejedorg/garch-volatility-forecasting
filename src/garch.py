"""Modelo GARCH(1,1) (Bollerslev, 1986) para la volatilidad condicional de
una serie de retornos, estimado por máxima verosimilitud.

    r_t = mu + eps_t,        eps_t = sigma_t * z_t,   z_t ~ N(0,1) iid
    sigma_t^2 = omega + alpha * eps_(t-1)^2 + beta * sigma_(t-1)^2

omega, alpha, beta se estiman maximizando la log-verosimilitud de los
retornos observados bajo este modelo. La recursión de sigma_t^2 y la propia
función de verosimilitud están escritas a mano; solo la MAXIMIZACIÓN
numérica de esa función se delega en scipy.optimize.minimize -- igual que
el resto del portfolio usa scipy.stats.norm para la CDF normal en vez de
reimplementarla: reimplementar un optimizador BFGS no es la parte del
modelo que se está aprendiendo aquí, la recursión GARCH sí lo es.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.garch import (
    ALPHA_INIT,
    BETA_INIT,
    STATIONARITY_MAX,
    TRADING_DAYS_PER_YEAR,
)


def conditional_variance(eps: np.ndarray, omega: float, alpha: float, beta: float) -> np.ndarray:
    """Recursión GARCH(1,1) explícita: sigma_t^2 para cada t de la serie de
    shocks eps_t = r_t - mu.

    sigma_0^2 se inicializa a la varianza muestral de eps (la mejor
    estimación disponible de la varianza "de largo plazo" antes de observar
    ningún dato específico del día 0).
    """
    n = len(eps)
    sigma2 = np.empty(n)
    sigma2[0] = np.var(eps)

    for t in range(1, n):
        sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]

    return sigma2


def neg_log_likelihood(params: np.ndarray, eps: np.ndarray) -> float:
    """-log L bajo z_t ~ N(0,1): para cada t,

        log f(eps_t) = -0.5 * [ log(2*pi) + log(sigma_t^2) + eps_t^2 / sigma_t^2 ]

    Se maximiza log L <=> se minimiza -log L (scipy.optimize.minimize solo
    minimiza), sumando sobre todas las observaciones.
    """
    omega, alpha, beta = params
    sigma2 = conditional_variance(eps, omega, alpha, beta)

    log_likelihood = -0.5 * (np.log(2 * np.pi) + np.log(sigma2) + eps**2 / sigma2)
    return -np.sum(log_likelihood)


def fit_garch(returns: pd.Series) -> tuple[float, float, float]:
    """Ajusta (omega, alpha, beta) por máxima verosimilitud.

    mu se fija como la media muestral de los retornos (estimación previa,
    estándar en la práctica: GARCH modela la varianza, no la media). eps_t
    = r_t - mu es la serie de shocks que alimenta la recursión.

    Restricciones: omega > 0 (varianza no puede ser negativa), alpha, beta
    >= 0 (misma razón), alpha + beta < STATIONARITY_MAX (< 1, para que el
    proceso sea estacionario y tenga una varianza incondicional finita).

    Detalle numérico importante #1 (escala): los retornos diarios en forma
    decimal (p.ej. 0.01 = 1%) hacen que omega salga del orden de 1e-6,
    mientras que alpha y beta son de orden 0.1-1 -- tres parámetros en
    escalas tan distintas hacen que el gradiente numérico de SLSQP quede
    mal condicionado (un paso minúsculo en omega cambia la verosimilitud
    muchísimo más que el mismo paso en alpha/beta), y el optimizador puede
    "converger" sin moverse del punto de partida. La solución estándar de
    la práctica (la misma que usan librerías como `arch`) es optimizar
    sobre retornos en PORCENTAJE (x100): así omega_pct = omega * 100^2 queda
    en un orden de magnitud comparable a alpha/beta, y se deshace el
    reescalado al final (omega = omega_pct / 100^2) -- alpha y beta no
    cambian, son adimensionales.

    Detalle numérico importante #2 (óptimos locales): la superficie de
    verosimilitud de GARCH tiene más de un óptimo local -- se comprobó
    empíricamente que, para datos reales, SLSQP arrancando cerca de
    (alpha, beta) altos a veces converge a una solución de baja
    persistencia (beta ~ 0) con verosimilitud PEOR que la solución de alta
    persistencia típica de series financieras reales. Por eso se prueban
    varios puntos de partida (rejilla de (alpha0, beta0) candidatos) y se
    queda con el resultado de MENOR -log L (mayor verosimilitud) entre
    todos los que convergen -- una forma simple de optimización multi-arranque.

    Detalle numérico importante #3 (arranques con la varianza de los datos, diciembre de
    2026): los arranques de la rejilla original fijaban omega0 = 1e-6, que con alpha0 + beta0
    = 0.98 implica una varianza a largo plazo de 0.5 %^2 frente a los ~3 %^2 de AAPL. Lejos de
    los datos, SLSQP caía en la mitad de los casos en el óptimo local de beta = 0, aunque su
    verosimilitud es peor: bastaba con que cambiara el último precio unas décimas. Ahora cada
    arranque fija omega0 para que la varianza a largo plazo coincida con la de la muestra
    (omega0 = var * (1 - alpha0 - beta0), "variance targeting"), la rejilla cubre más
    persistencias, y se elige la mejor solución factible aunque SLSQP no la marque como
    convergida (a veces termina con "Positive directional derivative" en el óptimo).
    """
    mu = returns.mean()
    eps_pct = ((returns - mu) * 100).to_numpy()  # reescalado: ver nota #1 arriba

    sample_variance = float(eps_pct.var())
    start_grid = [
        (ALPHA_INIT, BETA_INIT), (0.03, 0.95), (0.05, 0.90), (0.10, 0.85),
        (0.15, 0.75), (0.05, 0.50), (0.20, 0.30), (0.30, 0.00),
    ]
    candidate_starts = [(sample_variance * (1 - a0 - b0), a0, b0) for a0, b0 in start_grid]
    bounds = [(1e-8, None), (0.0, 1.0), (0.0, 1.0)]
    constraints = [{"type": "ineq", "fun": lambda p: STATIONARITY_MAX - (p[1] + p[2])}]

    best_params, best_value = None, np.inf
    for start in candidate_starts:
        result = minimize(
            neg_log_likelihood, np.array(start), args=(eps_pct,),
            method="SLSQP", bounds=bounds, constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 500},
        )
        omega_try, alpha_try, beta_try = result.x
        feasible = omega_try > 0 and alpha_try >= 0 and beta_try >= 0 and alpha_try + beta_try <= STATIONARITY_MAX + 1e-9
        value = neg_log_likelihood(result.x, eps_pct) if feasible else np.inf
        if np.isfinite(value) and value < best_value:
            best_params, best_value = result.x, value

    if best_params is None:
        raise RuntimeError("Ningún arranque del ajuste GARCH llegó a una solución válida.")
    omega_pct, alpha, beta = best_params
    return float(omega_pct / 10_000), float(alpha), float(beta)


def forecast_variance(sigma2_last: float, eps2_last: float, omega: float, alpha: float,
                       beta: float, horizon_days: int) -> np.ndarray:
    """Pronostica sigma_(t+1)^2, ..., sigma_(t+horizon)^2 iterando la misma
    recursión hacia delante, pero sin ningún shock nuevo observado: se
    sustituye eps_(t+h-1)^2 por su valor esperado bajo el modelo,
    E[eps_(t+h-1)^2] = sigma_(t+h-1)^2 (para h>1; para h=1 se usa el último
    shock realmente observado, eps2_last).

    A medida que crece el horizonte, sigma_h^2 converge a la varianza
    incondicional omega / (1 - alpha - beta): sin nueva información, el
    mejor pronóstico de la varianza tiende a su media de largo plazo.
    """
    forecasts = np.empty(horizon_days)

    forecasts[0] = omega + alpha * eps2_last + beta * sigma2_last
    for h in range(1, horizon_days):
        forecasts[h] = omega + (alpha + beta) * forecasts[h - 1]

    return forecasts


def forecast_annualized_volatility(returns: pd.Series, omega: float, alpha: float, beta: float,
                                    horizon_days: int) -> float:
    """Volatilidad anualizada pronosticada a horizon_days: promedia la
    varianza pronosticada sobre el horizonte (la varianza acumulada a T
    días es la suma de las varianzas diarias, bajo shocks no
    autocorrelacionados condicionalmente) y anualiza."""
    mu = returns.mean()
    eps = (returns - mu).to_numpy()

    sigma2 = conditional_variance(eps, omega, alpha, beta)
    forecasts = forecast_variance(sigma2[-1], eps[-1] ** 2, omega, alpha, beta, horizon_days)

    avg_daily_variance = forecasts.mean()
    return float(np.sqrt(avg_daily_variance * TRADING_DAYS_PER_YEAR))


if __name__ == "__main__":
    # Verificación round-trip: simulo un proceso GARCH(1,1) sintético con
    # (omega, alpha, beta) conocidos, y compruebo que fit_garch los recupera.
    #
    # Igual que en el round-trip de Proyecto 7 (merton.py): la recuperación
    # exacta de los parámetros generadores está limitada por el ruido de
    # muestreo de una única trayectoria simulada, así que se espera un
    # resultado "en el orden de magnitud correcto", no una igualdad exacta.
    rng = np.random.default_rng(7)
    n = 2000
    omega_real, alpha_real, beta_real = 2e-6, 0.10, 0.85

    eps_sim = np.empty(n)
    sigma2_sim = np.empty(n)
    sigma2_sim[0] = omega_real / (1 - alpha_real - beta_real)
    eps_sim[0] = np.sqrt(sigma2_sim[0]) * rng.standard_normal()

    for t in range(1, n):
        sigma2_sim[t] = omega_real + alpha_real * eps_sim[t - 1] ** 2 + beta_real * sigma2_sim[t - 1]
        eps_sim[t] = np.sqrt(sigma2_sim[t]) * rng.standard_normal()

    returns_sim = pd.Series(eps_sim)  # mu = 0 en la simulación
    omega_hat, alpha_hat, beta_hat = fit_garch(returns_sim)

    print(f"omega: real = {omega_real:.2e} | estimado = {omega_hat:.2e}")
    print(f"alpha: real = {alpha_real:.4f} | estimado = {alpha_hat:.4f}")
    print(f"beta:  real = {beta_real:.4f} | estimado = {beta_hat:.4f}")
    print(f"persistencia (alpha+beta): real = {alpha_real + beta_real:.4f} | estimada = {alpha_hat + beta_hat:.4f}")
