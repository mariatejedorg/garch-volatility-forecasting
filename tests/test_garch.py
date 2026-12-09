"""Tests de `garch.py`: recursión de la varianza, verosimilitud, ajuste y pronóstico."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.stats import norm

from config.garch import FORECAST_HORIZON_DAYS, FORECAST_HORIZON_SESSIONS, STATIONARITY_MAX, TRADING_DAYS_PER_YEAR
from garch import (
    conditional_variance,
    fit_garch,
    forecast_annualized_volatility,
    forecast_variance,
    neg_log_likelihood,
)

OMEGA, ALPHA, BETA = 2e-6, 0.10, 0.85
UNCONDITIONAL = OMEGA / (1 - ALPHA - BETA)  # varianza de largo plazo del proceso


def _simulate_garch(n: int, seed: int, omega=OMEGA, alpha=ALPHA, beta=BETA) -> pd.Series:
    """Proceso GARCH(1,1) sintético de parámetros conocidos (mismo esquema que el
    bloque __main__ de garch.py)."""
    rng = np.random.default_rng(seed)
    eps, sigma2 = np.empty(n), np.empty(n)
    sigma2[0] = omega / (1 - alpha - beta)
    eps[0] = np.sqrt(sigma2[0]) * rng.standard_normal()
    for t in range(1, n):
        sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
        eps[t] = np.sqrt(sigma2[t]) * rng.standard_normal()
    return pd.Series(eps)


@pytest.fixture(scope="module")
def long_sample() -> pd.Series:
    return _simulate_garch(6000, seed=3)


@pytest.fixture(scope="module")
def fitted(long_sample) -> tuple[float, float, float]:
    """Un único ajuste sobre la muestra larga, compartido por varios tests (tarda unos segundos)."""
    return fit_garch(long_sample)


# ------------------------------------------------------------- recursión
def test_conditional_variance_matches_the_recursion_done_by_hand():
    eps = np.array([0.01, -0.02, 0.03])
    omega, alpha, beta = 1e-5, 0.1, 0.8
    start = np.var(eps)
    second = omega + alpha * 0.01**2 + beta * start
    third = omega + alpha * 0.02**2 + beta * second

    assert conditional_variance(eps, omega, alpha, beta) == pytest.approx([start, second, third])


def test_without_arch_and_garch_terms_the_variance_is_the_constant_omega():
    sigma2 = conditional_variance(np.array([0.01, 0.5, -0.3, 0.02]), 4e-4, 0.0, 0.0)

    assert sigma2[1:] == pytest.approx([4e-4, 4e-4, 4e-4])


def test_a_large_shock_raises_the_variance_of_the_following_day_only():
    calm = np.full(50, 0.01)
    shocked = calm.copy()
    shocked[20] = 0.10

    difference = conditional_variance(shocked, OMEGA, ALPHA, BETA) - conditional_variance(calm, OMEGA, ALPHA, BETA)
    # La varianza del día 0 es la muestral de toda la serie, así que ya difiere entre las dos
    # series; esa diferencia inicial se arrastra multiplicada por beta cada día. Se descuenta.
    difference -= difference[0] * BETA ** np.arange(50)

    assert difference[:21] == pytest.approx(0.0, abs=1e-15)  # hasta el día del shock, nada
    assert difference[21] == pytest.approx(ALPHA * (0.10**2 - 0.01**2))  # al día siguiente, alpha * shock^2
    assert difference[22:] == pytest.approx(difference[21] * BETA ** np.arange(1, 29))  # y decae con beta


def test_conditional_variance_is_always_positive(long_sample):
    assert (conditional_variance(long_sample.to_numpy(), OMEGA, ALPHA, BETA) > 0).all()


# ---------------------------------------------------------- verosimilitud
def test_with_constant_variance_the_likelihood_is_the_plain_gaussian_one():
    eps = np.random.default_rng(0).normal(0, 1.3, size=500)
    variance = np.var(eps)

    # alpha = beta = 0 y omega = varianza muestral: sigma_t^2 es constante para todo t.
    expected = -norm.logpdf(eps, loc=0.0, scale=np.sqrt(variance)).sum()

    assert neg_log_likelihood(np.array([variance, 0.0, 0.0]), eps) == pytest.approx(expected)


def test_the_true_parameters_are_more_likely_than_clearly_wrong_ones(long_sample):
    eps = long_sample.to_numpy()
    at_truth = neg_log_likelihood(np.array([OMEGA, ALPHA, BETA]), eps)

    assert at_truth < neg_log_likelihood(np.array([OMEGA, 0.40, 0.10]), eps)
    assert at_truth < neg_log_likelihood(np.array([UNCONDITIONAL, 0.0, 0.0]), eps)  # sin clustering


# ------------------------------------------------------------------ ajuste
def test_fit_recovers_the_parameters_of_a_long_simulated_series(fitted):
    omega_hat, alpha_hat, beta_hat = fitted

    assert alpha_hat == pytest.approx(ALPHA, abs=0.02)
    assert beta_hat == pytest.approx(BETA, abs=0.03)
    assert alpha_hat + beta_hat == pytest.approx(ALPHA + BETA, abs=0.02)
    assert OMEGA / 2 < omega_hat < OMEGA * 2  # omega es el parámetro peor identificado


def test_the_fitted_likelihood_is_at_least_as_good_as_the_one_at_the_true_parameters(fitted, long_sample):
    # Propiedad de un máximo: ningún otro punto, tampoco el verdadero, puede ser más verosímil.
    eps = (long_sample - long_sample.mean()).to_numpy()

    assert neg_log_likelihood(np.array(fitted), eps) <= neg_log_likelihood(np.array([OMEGA, ALPHA, BETA]), eps)


def test_the_fit_respects_positivity_and_stationarity(fitted):
    omega_hat, alpha_hat, beta_hat = fitted

    assert omega_hat > 0 and alpha_hat >= 0 and beta_hat >= 0
    assert alpha_hat + beta_hat < STATIONARITY_MAX + 1e-9


def test_rescaling_the_returns_only_rescales_omega():
    # alpha y beta no tienen unidades; omega es una varianza y escala con el cuadrado.
    returns = _simulate_garch(2000, seed=7)
    omega_1, alpha_1, beta_1 = fit_garch(returns)
    omega_3, alpha_3, beta_3 = fit_garch(3 * returns)

    assert alpha_3 == pytest.approx(alpha_1, abs=5e-3)
    assert beta_3 == pytest.approx(beta_1, abs=5e-3)
    assert omega_3 == pytest.approx(9 * omega_1, rel=0.05)


# --------------------------------------------------------------- pronóstico
def test_one_day_forecast_is_the_recursion_applied_once():
    forecasts = forecast_variance(sigma2_last=4e-4, eps2_last=9e-4, omega=OMEGA, alpha=ALPHA, beta=BETA, horizon_days=1)

    assert forecasts == pytest.approx([OMEGA + ALPHA * 9e-4 + BETA * 4e-4])


def test_forecast_converges_geometrically_to_the_unconditional_variance():
    forecasts = forecast_variance(4e-4, 9e-4, OMEGA, ALPHA, BETA, horizon_days=400)
    gaps = forecasts - UNCONDITIONAL

    # La distancia a la varianza de largo plazo se multiplica por (alpha + beta) cada día.
    assert gaps[1:] / gaps[:-1] == pytest.approx(ALPHA + BETA)
    assert forecasts[-1] == pytest.approx(UNCONDITIONAL, rel=1e-6)


def test_starting_at_the_unconditional_variance_the_forecast_stays_there():
    forecasts = forecast_variance(UNCONDITIONAL, UNCONDITIONAL, OMEGA, ALPHA, BETA, horizon_days=30)

    assert forecasts == pytest.approx(UNCONDITIONAL)


def test_annualized_forecast_averages_the_daily_variances_and_scales_by_252(long_sample):
    eps = (long_sample - long_sample.mean()).to_numpy()
    sigma2 = conditional_variance(eps, OMEGA, ALPHA, BETA)
    forecasts = forecast_variance(sigma2[-1], eps[-1] ** 2, OMEGA, ALPHA, BETA, 30)

    annualized = forecast_annualized_volatility(long_sample, OMEGA, ALPHA, BETA, horizon_days=30)

    assert annualized == pytest.approx(np.sqrt(forecasts.mean() * TRADING_DAYS_PER_YEAR))


def test_over_a_very_long_horizon_the_forecast_is_the_long_run_volatility(long_sample):
    annualized = forecast_annualized_volatility(long_sample, OMEGA, ALPHA, BETA, horizon_days=20_000)

    assert annualized == pytest.approx(np.sqrt(UNCONDITIONAL * TRADING_DAYS_PER_YEAR), rel=1e-2)


def _shocked_garch_path(seed: int, n: int = 750) -> pd.Series:
    """GARCH(1,1) sintético con escala de AAPL y un shock del 14% (como el de abril de 2025)."""
    rng = np.random.default_rng(seed)
    omega, alpha, beta = 1.5e-5, 0.07, 0.86
    eps, sigma2 = np.empty(n), omega / (1 - alpha - beta)
    for t in range(n):
        eps[t] = 0.14 if t == 330 else np.sqrt(sigma2) * rng.standard_normal()
        sigma2 = omega + alpha * eps[t] ** 2 + beta * sigma2
    return pd.Series(eps + 0.0008)


def test_the_fit_does_not_stop_at_the_low_persistence_local_optimum():
    """H10: con esta serie, la rejilla anterior (omega0 = 1e-6) acababa en beta = 0, con una
    verosimilitud peor. Arrancando con la varianza de los datos se llega al óptimo bueno."""
    returns = _shocked_garch_path(seed=4)
    eps_pct = ((returns - returns.mean()) * 100).to_numpy()

    omega, alpha, beta = fit_garch(returns)

    assert beta > 0.9
    best_without_beta = minimize(
        neg_log_likelihood, np.array([2.0, 0.3, 0.0]), args=(eps_pct,),
        method="L-BFGS-B", bounds=[(1e-8, None), (0.0, 1.0), (0.0, 0.0)],
    )
    assert neg_log_likelihood(np.array([omega * 10_000, alpha, beta]), eps_pct) < best_without_beta.fun


def test_a_tiny_change_in_the_last_return_does_not_flip_the_fit():
    """H10: con datos de mercado, mover unas décimas el último precio hacía saltar el ajuste de
    persistencia 0.92 a 0.28. Ahora el resultado es estable."""
    returns = _shocked_garch_path(seed=4)
    persistences = []
    for change in np.linspace(-0.003, 0.003, 7):
        shifted = returns.copy()
        shifted.iloc[-1] += change
        _, alpha, beta = fit_garch(shifted)
        persistences.append(alpha + beta)

    assert max(persistences) - min(persistences) < 0.01


def test_the_forecast_horizon_covers_the_same_calendar_month_as_the_option_expiry():
    """O1: la IV se toma a 30 días naturales y el GARCH avanza por sesiones: 21, no 30."""
    assert FORECAST_HORIZON_DAYS == 30
    assert FORECAST_HORIZON_SESSIONS == 21
    assert FORECAST_HORIZON_SESSIONS / TRADING_DAYS_PER_YEAR == pytest.approx(FORECAST_HORIZON_DAYS / 365, abs=0.5 / 252)
