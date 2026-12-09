# 📉 GARCH Volatility Forecasting

> Three answers to the same question — "how volatile is this stock?" — historical, forecasted (GARCH, estimated by maximum likelihood) and implied by the market, compared side by side.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-vectorized-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-MLE%20optimizer-8CAAE6?logo=scipy&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-dashboard-3F4F75?logo=plotly&logoColor=white)
![yfinance](https://img.shields.io/badge/yfinance-market%20data-blueviolet)
![tests](https://github.com/mariatejedorg/garch-volatility-forecasting/actions/workflows/tests.yml/badge.svg)

---

## What it does

Implements **GARCH(1,1)** (Bollerslev, 1986), the industry-standard econometric model for volatility clustering — the well-documented fact that volatile days cluster together instead of being independently scattered in time. The model's three parameters are estimated by **maximum likelihood**, written explicitly (the conditional-variance recursion and the log-likelihood function are hand-coded; only the numerical maximization itself is delegated to `scipy.optimize`).

With the fitted model, the project forecasts volatility forward and compares it against two other ways of answering "how volatile will this stock be": **historical** volatility (a simple rolling standard deviation of past returns) and **implied** volatility (what the options market is currently pricing in — reusing the live implied-vol engine built in Project 6, unmodified, on the same ticker).

## Why this project is different from the rest of the portfolio

It's the first project in the portfolio built around **maximum likelihood estimation** of a statistical model, rather than a closed-form pricing formula (Black-Scholes, Projects 6-7) or a direct numerical simulation (Monte Carlo, Project 3). It's also the project that **closes a triangle**: historical volatility (Projects 1/3), implied volatility (Project 6), and now forecasted volatility, all three computed for the same underlying and compared directly.

## Dashboard preview

| Volatility clustering | Three volatility estimates compared |
|---|---|
| ![Volatility clustering](outputs/volatility_clustering.png) | ![Volatility comparison](outputs/volatility_comparison.png) |

The full interactive version is in [`outputs/dashboard.html`](outputs/dashboard.html): just double-click to open it, no server required.

## Project structure

```
garch-volatility-forecasting/
├── README.md
├── requirements.txt
├── config/
│   └── garch.py             <- ticker, historical window, forecast horizon, optimizer starting points
├── data/                    <- cached price snapshot (record, not a read cache)
├── notebooks/               <- Jupyter exploration
├── src/
│   ├── data.py                 <- historical prices -> daily log returns (yfinance)
│   ├── garch.py                  <- the model: conditional-variance recursion, log-likelihood, MLE fit, forecast
│   ├── market_iv.py                <- reuses Project 6's implied-vol engine to fetch today's market IV
│   ├── visualize.py                  <- static charts (matplotlib): clustering band + 3-way comparison
│   ├── dashboard.py                    <- interactive dashboard (Plotly) -> outputs/dashboard.html
│   └── main.py                           <- orchestrates the pipeline
└── outputs/                 <- generated charts and dashboard
```

## How to run it

```bash
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/main.py
```

On completion, the console prints the fitted GARCH parameters and the three-way volatility comparison, and the following are generated in `outputs/`: `volatility_clustering.png`, `volatility_comparison.png` and `dashboard.html`.

### A note on SSL certificates
Same mechanism as in the earlier projects: if `yfinance` fails with `CERTIFICATE_VERIFY_FAILED` (typical with antivirus software that inspects HTTPS traffic, e.g. Norton), `src/data.py` automatically uses a local certificate bundle at `.certs/cacert.pem` if present.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They check the variance recursion by hand, the likelihood against the plain Gaussian one in the constant-variance case, that the fit recovers the parameters of a long simulated series and reaches a likelihood at least as high as the true parameters, and that the forecast converges geometrically to the long-run variance. The market implied-volatility lookup is tested on a synthetic option chain. The tests run offline on synthetic data: they never download anything and never write into `outputs/` or `data/`.

## The model: GARCH(1,1)

```
r_t = mu + eps_t,          eps_t = sigma_t * z_t,  z_t ~ N(0,1) iid
sigma_t^2 = omega + alpha * eps_(t-1)^2 + beta * sigma_(t-1)^2
```

`omega, alpha, beta` (with `omega>0`, `alpha,beta>=0`, `alpha+beta<1` for stationarity) are estimated by **maximizing the log-likelihood** of the observed returns under the model:

```
log L = -0.5 * sum_t [ log(2*pi) + log(sigma_t^2) + eps_t^2 / sigma_t^2 ]
```

`sigma_t^2` is computed by the recursion above, hand-coded; `scipy.optimize.minimize` maximizes the resulting likelihood (by minimizing its negative) — the same principle as the rest of the portfolio using `scipy.stats.norm` for the normal CDF instead of reimplementing it: the part being learned here is the GARCH recursion and the likelihood itself, not a general-purpose BFGS optimizer.

**Two numerical issues found and fixed while building this** (see `src/garch.py` docstrings for the full detail, and both are worth being able to explain in an interview):
1. **Parameter scaling**: with daily returns in decimal form, `omega` comes out around `1e-6` while `alpha`/`beta` are `O(0.1-1)` — three parameters on wildly different scales badly condition SLSQP's numerical gradient, and the optimizer can report "success" without moving from its starting point. Fixed by optimizing on **percent-scale** returns (`x100`), the same convention used by the `arch` Python library, and rescaling `omega` back afterward.
2. **Local optima**: the GARCH likelihood surface has more than one local optimum. Fitting on real AAPL data, most starting points converged to a low-persistence solution (`beta≈0.005`) that turned out to have a *worse* likelihood than a high-persistence solution (`beta≈0.88`) found from a different starting point — the kind of financially unrealistic result that would go unnoticed without checking. Fixed with a multi-start procedure: try several starting points, keep the one with the highest likelihood. The first version of that procedure was not enough (see the correction below): every start now sets `omega` so that the long-run variance matches the sample variance (variance targeting).

**Forecasting**: iterating the recursion forward without new observations, substituting `E[eps_(t+h)^2] = sigma_(t+h)^2` for `h>1`, the forecast converges to the unconditional variance `omega / (1 - alpha - beta)` as the horizon grows — annualized, this is directly comparable to the implied volatility. The model steps in trading sessions, so the 30-calendar-day horizon of the option it is compared with is 21 sessions.

## Correction (December 2026)

- **The forecast horizon was in the wrong unit.** The implied volatility is taken at the expiry closest to 30 calendar days, but the GARCH forecast iterated 30 steps of one trading session each, about 43 calendar days, and the historical figure used the last 30 sessions too. Both now use 21 sessions (30 × 252 / 365), so the three numbers cover the same month. On today's data, the GARCH forecast moves from 24.86% to 24.43% (a longer horizon is closer to the long-run 26.3%) and the historical volatility from 24.68% to 17.16%, because the last 30 sessions still contained a volatile stretch that the last 21 do not.
- **The multi-start fit could still end in the wrong optimum.** Its starting points used `omega = 1e-6`, which with `alpha + beta = 0.98` implies a long-run variance almost six times below AAPL's. Run twice on 9 December 2026, minutes apart, the fit gave persistence 0.92 once and 0.28 (`beta = 0`, worse likelihood) the other, and moving the last price by a few tenths of a percent flipped it in 21 of 41 trials. With variance-targeted starts it stays at 0.915 in all of them. Two tests reproduce the failure on a synthetic series. Project 20, which refits this model in rolling windows, was rerun.

## Results

_(live data on 9 December 2026, during US market hours so the option quotes are current — ticker AAPL, same as Project 6, so the implied-vol comparison is on the same underlying)_

| | Value |
|---|---|
| Underlying | AAPL |
| Historical window used for fitting | 3 years (751 daily returns) |
| Fitted omega | 2.316e-05 |
| Fitted alpha | 0.0713 |
| Fitted beta | 0.8441 |
| Persistence (alpha + beta) | 0.9154 |
| Historical volatility (last 21 sessions, annualized) | 17.16% |
| GARCH forecasted volatility (30 calendar days = 21 sessions, annualized) | 24.43% |
| Market implied volatility (ATM, expiry 8 January 2027) | 21.49% |

## Key findings

- **High persistence (0.92) is the expected stylized fact, and it's visible directly in the clustering chart**: a single large shock (the return spike of April 2025) widens the `±sigma_t` band for weeks afterward before it decays back — this is exactly what `alpha+beta` close to 1 means mechanically: today's variance depends heavily on yesterday's, so a shock's effect persists rather than vanishing immediately.
- **The three estimates disagree, and the order says something**: GARCH forecast (24.43%) > implied (21.49%) > historical (17.16%). The last month has been calm, so the trailing realized volatility is low; GARCH, knowing that volatility *mean-reverts*, forecasts a move back toward its long-run level (26.3%); the market sits in between. With persistence 0.92 the pull toward the long-run level is fast, so over one month GARCH stays well above what has just been realized.
- **Implied vol usually carries a volatility risk premium over a real-world forecast** (options tend to be priced slightly "expensive" relative to subsequently realized volatility, compensating sellers for tail risk). In this snapshot the GARCH forecast is about 3 points *above* the implied volatility, a reminder that the premium is a statistical tendency across many periods, and that a GARCH forecast fitted on three years that include April 2025 carries that episode in its long-run level.

## Concepts to be able to explain in an interview

- **Volatility clustering**: why it happens (information arrives in bursts, and market participants' reaction to shocks doesn't dissipate instantly), and why it's the core stylized fact GARCH is built to capture, unlike a simple rolling standard deviation.
- **What `alpha` and `beta` mean separately**: `alpha` is the reaction to a fresh shock, `beta` is how much of yesterday's variance carries over — `alpha+beta` (persistence) measures how slowly a volatility shock decays.
- **Why the forecast converges to the unconditional variance**: without new information, the best forecast of variance far in the future is its long-run average — the same intuition as mean reversion.
- **The two numerical pitfalls fixed in this project** (parameter scaling, local optima) — both are concrete, defensible examples of "getting a numerically plausible-looking answer that is actually wrong," a useful story for questions about model validation and debugging.
