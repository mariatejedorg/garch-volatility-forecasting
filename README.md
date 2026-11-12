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
2. **Local optima**: the GARCH likelihood surface has more than one local optimum. Fitting on real AAPL data, most starting points converged to a low-persistence solution (`beta≈0.005`) that turned out to have a *worse* likelihood than a high-persistence solution (`beta≈0.88`) found from a different starting point — the kind of financially unrealistic result that would go unnoticed without checking. Fixed with a simple multi-start procedure: try several starting points, keep the one with the highest likelihood.

**Forecasting**: iterating the recursion forward without new observations, substituting `E[eps_(t+h)^2] = sigma_(t+h)^2` for `h>1`, the forecast converges to the unconditional variance `omega / (1 - alpha - beta)` as the horizon grows — annualized, this is directly comparable to the implied volatility.

## Results

_(live data — ticker AAPL, same as Project 6, so the implied-vol comparison is on the same underlying)_

| | Value |
|---|---|
| Underlying | AAPL |
| Historical window used for fitting | 3 years (752 daily returns) |
| Fitted omega | 1.561e-05 |
| Fitted alpha | 0.0664 |
| Fitted beta | 0.8768 |
| Persistence (alpha + beta) | 0.9431 |
| Historical volatility (rolling 30d, annualized) | 31.75% |
| GARCH forecasted volatility (30-day horizon, annualized) | 26.97% |
| Market implied volatility (ATM, nearest expiration) | 25.97% |

## Key findings

- **High persistence (0.94) is the expected stylized fact, and it's visible directly in the clustering chart**: a single large shock (the return spike around early 2025) widens the `±sigma_t` band for weeks afterward before it decays back — this is exactly what `alpha+beta` close to 1 means mechanically: today's variance depends heavily on yesterday's, so a shock's effect persists rather than vanishing immediately.
- **The three volatility estimates land close together but in the expected order for this snapshot**: historical (31.75%) > GARCH forecast (26.97%) > implied (25.97%). The historical figure sits highest here because the trailing 30 days happen to include the volatile stretch visible in the clustering chart, while GARCH — knowing that high volatility tends to *mean-revert* — correctly forecasts something lower than the recent realized figure, landing close to the market's own implied volatility.
- **Implied vol usually carries a volatility risk premium over GARCH's real-world forecast** (options tend to be priced slightly "expensive" relative to subsequently realized volatility, compensating sellers for tail risk) — in this particular snapshot the gap is small and even slightly inverted, a reminder that the premium is a statistical tendency observed on average across many periods, not a guarantee in any single one.

## Concepts to be able to explain in an interview

- **Volatility clustering**: why it happens (information arrives in bursts, and market participants' reaction to shocks doesn't dissipate instantly), and why it's the core stylized fact GARCH is built to capture, unlike a simple rolling standard deviation.
- **What `alpha` and `beta` mean separately**: `alpha` is the reaction to a fresh shock, `beta` is how much of yesterday's variance carries over — `alpha+beta` (persistence) measures how slowly a volatility shock decays.
- **Why the forecast converges to the unconditional variance**: without new information, the best forecast of variance far in the future is its long-run average — the same intuition as mean reversion.
- **The two numerical pitfalls fixed in this project** (parameter scaling, local optima) — both are concrete, defensible examples of "getting a numerically plausible-looking answer that is actually wrong," a useful story for questions about model validation and debugging.
