# %% [markdown]
# # Week 1 worked examples: returns, risk premia and performance measurement
#
# *Investment Strategies: Theory, Evidence and Implementation*
#
# This notebook accompanies the Week 1 lecture notes. All data are simulated with known parameters, so every estimate can be compared with the true value. The examples cover (1) compounding and volatility drag, (2) the estimation of Sharpe ratios, alphas, drawdowns and Sortino ratios, (3) the sampling distribution of the Sharpe ratio and the Lo (2002) standard error, and (4) the Treynor and Mazuy (1966) regression applied to a market timer and an option seller.
#
# The code uses functions only, so that each step can be read and reused independently.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

rng = np.random.default_rng(seed=2026)
plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# %% [markdown]
# ## 1. Compounding and volatility drag
#
# Two strategies have the same arithmetic mean monthly return of 0.8% but volatilities of 3% and 9% per month. The approximation $G \approx \bar R - \tfrac12 \sigma^2$ predicts that the second compounds more slowly. We simulate 20 years and compare the median terminal wealth across 10,000 paths.

# %%
def simulate_normal_returns(mean, vol, n_periods, n_paths, rng):
    """Draw i.i.d. normal simple returns with shape (n_periods, n_paths)."""
    return rng.normal(mean, vol, size=(n_periods, n_paths))


def geometric_mean(returns, axis=0):
    """Per-period geometric mean of simple returns."""
    return np.exp(np.log1p(returns).mean(axis=axis)) - 1


months = 240
low = simulate_normal_returns(0.008, 0.03, months, 10_000, rng)
high = simulate_normal_returns(0.008, 0.09, months, 10_000, rng)

summary = pd.DataFrame({
    "arithmetic mean": [low.mean(), high.mean()],
    "median geometric mean": [np.median(geometric_mean(low)), np.median(geometric_mean(high))],
    "approximation A - s^2/2": [0.008 - 0.5 * 0.03**2, 0.008 - 0.5 * 0.09**2],
    "median terminal wealth": [np.median(np.prod(1 + low, axis=0)), np.median(np.prod(1 + high, axis=0))],
}, index=["vol 3%", "vol 9%"])
summary

# %% [markdown]
# The high-volatility strategy has the same expected one-month return but a much lower median terminal wealth. The approximation tracks the simulated geometric mean closely. Volatility drag is a property of compounding, not of skill, which is why leverage decisions (Weeks 6 and 12) cannot be separated from return forecasts.

# %% [markdown]
# ## 2. Performance measures on a simulated strategy
#
# We simulate ten years of monthly market excess returns and a strategy with true parameters $\alpha = 0.25\%$ per month, $\beta = 0.8$ and residual volatility $3\%$ per month. The functions below compute the measures defined in Section 4 of the notes.

# %%
def sharpe_ratio(excess, periods_per_year=12):
    """Annualised Sharpe ratio of a series of excess returns."""
    return np.sqrt(periods_per_year) * excess.mean() / excess.std(ddof=1)


def capm_regression(excess_p, excess_m, hac_lags=3):
    """OLS of strategy on market excess returns with Newey-West standard errors."""
    X = sm.add_constant(excess_m)
    return sm.OLS(excess_p, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})


def drawdown_series(returns):
    """Drawdown of cumulative wealth relative to its running maximum."""
    wealth = np.cumprod(1 + returns)
    return wealth / np.maximum.accumulate(wealth) - 1


def sortino_ratio(returns, target=0.0, periods_per_year=12):
    """Annualised Sortino ratio with downside deviation around a target."""
    downside = np.minimum(returns - target, 0.0)
    return np.sqrt(periods_per_year) * (returns.mean() - target) / np.sqrt(np.mean(downside**2))


T = 120
mkt = rng.normal(0.005, 0.045, T)
alpha_true, beta_true, resid_vol = 0.0025, 0.8, 0.03
strat = alpha_true + beta_true * mkt + rng.normal(0, resid_vol, T)

fit = capm_regression(strat, mkt)
resid_sd = np.std(fit.resid, ddof=2)
measures = pd.Series({
    "Sharpe (strategy)": sharpe_ratio(strat),
    "Sharpe (market)": sharpe_ratio(mkt),
    "alpha, annual": 12 * fit.params[0],
    "alpha t-stat (Newey-West)": fit.tvalues[0],
    "beta": fit.params[1],
    "appraisal ratio, annual": np.sqrt(12) * fit.params[0] / resid_sd,
    "Treynor ratio, annual": 12 * strat.mean() / fit.params[1],
    "Sortino (strategy)": sortino_ratio(strat),
    "max drawdown (strategy)": drawdown_series(strat).min(),
    "max drawdown (market)": drawdown_series(mkt).min(),
})
measures

# %% [markdown]
# The true annual appraisal ratio is $\sqrt{12}\times 0.0025/0.03 = 0.289$. The estimate differs from it because of sampling error, which Section 3 quantifies. The combined Sharpe ratio formula of the notes, $\mathit{SR}^2_{\text{combined}} = \mathit{SR}^2_m + (\alpha/\sigma_\varepsilon)^2$, can be checked directly by forming the optimal mix of the market and the hedged strategy.

# %%
def tangency_weights(excess_returns):
    """Tangency portfolio weights (normalised to sum to one) from sample moments."""
    mu = excess_returns.mean(axis=0)
    sigma = np.cov(excess_returns, rowvar=False)
    raw = np.linalg.solve(sigma, mu)
    return raw / raw.sum()


hedged = strat - fit.params[1] * mkt
assets = np.column_stack([mkt, hedged])
w = tangency_weights(assets)
combined = assets @ w
print(f"weights market/hedged: {w.round(3)}")
print(f"Sharpe of combination: {sharpe_ratio(combined):.3f}")
print(f"formula sqrt(SR_m^2 + AR^2): {np.sqrt(sharpe_ratio(mkt)**2 + sharpe_ratio(hedged)**2):.3f}")

# %% [markdown]
# The two numbers coincide up to the small sample correlation between the market and the hedged return. Note that the Sharpe ratio of the hedged return equals the appraisal ratio computed with the in-sample alpha.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(np.cumprod(1 + strat), label="strategy")
axes[0].plot(np.cumprod(1 + mkt), label="market")
axes[0].set_title("Cumulative wealth")
axes[0].legend()
axes[1].fill_between(range(T), drawdown_series(strat), 0, alpha=0.5, label="strategy")
axes[1].fill_between(range(T), drawdown_series(mkt), 0, alpha=0.4, label="market")
axes[1].set_title("Drawdowns")
axes[1].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. How precise is a ten-year Sharpe ratio?
#
# We now repeat the ten-year experiment 20,000 times for a strategy whose true annual Sharpe ratio is 0.6 and compare the dispersion of the estimates with the Lo (2002) approximation $\mathrm{SE}(\widehat{\mathit{SR}}) \approx \sqrt{(1+\tfrac12\mathit{SR}^2)/T}$, applied to monthly data and annualised.

# %%
def lo_standard_error(sr_per_period, n_obs):
    """Lo (2002) i.i.d. standard error of a per-period Sharpe ratio."""
    return np.sqrt((1 + 0.5 * sr_per_period**2) / n_obs)


sr_annual_true = 0.6
monthly_vol = 0.04
monthly_mean = sr_annual_true / np.sqrt(12) * monthly_vol
sims = simulate_normal_returns(monthly_mean, monthly_vol, T, 20_000, rng)
sr_hat = np.sqrt(12) * sims.mean(axis=0) / sims.std(axis=0, ddof=1)

se_lo = np.sqrt(12) * lo_standard_error(sr_annual_true / np.sqrt(12), T)
print(f"Monte Carlo standard deviation of annual SR: {sr_hat.std():.3f}")
print(f"Lo (2002) approximation:                    {se_lo:.3f}")
print(f"Share of samples with t > 2:                {(sr_hat / se_lo > 2).mean():.3f}")

plt.hist(sr_hat, bins=80, density=True, alpha=0.7)
plt.axvline(sr_annual_true, color="k", ls="--", label="true SR")
plt.title("Sampling distribution of a ten-year Sharpe ratio")
plt.xlabel("estimated annual Sharpe ratio")
plt.legend()
plt.show()

# %% [markdown]
# A strategy with a true Sharpe ratio of 0.6 delivers an estimate below 0.3 in a sizeable minority of decades, and it passes the conventional $t>2$ hurdle in fewer than half of them. The next cell shows how the probability of detection grows with the length of the track record.

# %%
def detection_probability(sr_annual, years, n_sims, rng, vol=0.04, crit=2.0):
    """Share of simulated track records whose Sharpe t-statistic exceeds crit."""
    n = int(12 * years)
    mean = sr_annual / np.sqrt(12) * vol
    r = simulate_normal_returns(mean, vol, n, n_sims, rng)
    sr_m = r.mean(axis=0) / r.std(axis=0, ddof=1)
    return np.mean(sr_m / lo_standard_error(sr_m, n) > crit)


years_grid = np.arange(2, 41, 2)
for sr in (0.3, 0.5, 1.0):
    probs = [detection_probability(sr, y, 4000, rng) for y in years_grid]
    plt.plot(years_grid, probs, marker="o", ms=3, label=f"true SR = {sr}")
plt.axhline(0.8, color="grey", ls=":")
plt.xlabel("track record (years)")
plt.ylabel("P(t > 2)")
plt.title("Probability of detecting a genuine Sharpe ratio")
plt.legend()
plt.show()

# %% [markdown]
# ## 4. Market timing and option-like payoffs
#
# The Treynor and Mazuy (1966) regression adds a squared market term. We simulate two strategies with the same average return: a timer who holds beta 1.2 in up markets and 0.4 in down markets, which produces a convex payoff, and an option seller who earns a small premium each month but loses when the market falls sharply, which produces a concave payoff.

# %%
def treynor_mazuy(excess_p, excess_m):
    """Regression of excess returns on market and squared market excess returns."""
    X = sm.add_constant(np.column_stack([excess_m, excess_m**2]))
    return sm.OLS(excess_p, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})


T_long = 360
m = rng.normal(0.005, 0.045, T_long)
timer = np.where(m > 0, 1.2, 0.4) * m + rng.normal(0, 0.01, T_long)
seller = 0.006 + 0.1 * m - 1.0 * np.maximum(-m - 0.04, 0) + rng.normal(0, 0.004, T_long)

rows = {}
for name, series in {"timer": timer, "option seller": seller}.items():
    res = treynor_mazuy(series, m)
    rows[name] = {"alpha (annual)": 12 * res.params[0], "beta": res.params[1],
                  "gamma": res.params[2], "gamma t-stat": res.tvalues[2],
                  "Sharpe": sharpe_ratio(series)}
pd.DataFrame(rows).T

# %%
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(m, timer, s=8, alpha=0.6, label="timer")
ax.scatter(m, seller, s=8, alpha=0.6, label="option seller")
ax.set_xlabel("market excess return")
ax.set_ylabel("strategy excess return")
ax.set_title("Convex and concave payoffs")
ax.legend()
plt.show()

# %% [markdown]
# The timer shows a positive $\gamma$ and the option seller a negative one. The option seller also displays an attractive Sharpe ratio and a positive intercept, which illustrates the warning in the notes: a high Sharpe ratio built on a concave payoff may be compensation for crash risk rather than evidence of skill. Weeks 9 and 11 return to this point.
#
# ## Exercises
#
# 1. Change the residual volatility in Section 2 to 6% and recompute the measures. Which measures change and which do not, and why?
# 2. Introduce first-order autocorrelation of 0.3 into the monthly returns of Section 3 (for example with an AR(1) recursion) and compare the Monte Carlo dispersion of the annualised Sharpe ratio with the i.i.d. Lo approximation.
# 3. In Section 4, increase the premium earned by the option seller until its annual alpha exceeds 4%. How large is its worst month in a 30-year sample?
