# %% [markdown]
# # Week 6 worked examples: trend-following and momentum
#
# *Investment Strategies: Theory, Evidence and Implementation*
#
# We simulate 30 futures markets whose expected returns drift slowly over time and whose volatilities change, then (1) build the volatility-scaled time-series momentum (TSMOM) strategy of Moskowitz, Ooi and Pedersen (2012), (2) compare look-back horizons, (3) show the "smile" of trend returns against an equity index and estimate the Treynor and Mazuy (1966) regression, (4) verify the autocovariance decomposition of trend profits, and (5) measure the value of volatility scaling.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

rng = np.random.default_rng(seed=6)
plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# %% [markdown]
# ## 1. Simulating futures markets with trends
#
# Each market $i$ has monthly excess return $r_{it} = \mu_{it} + \sigma_{it}\, e_{it}$. The drift $\mu_{it}$ follows a persistent AR(1) process, which creates the positive autocorrelation that trend-followers exploit. Volatility follows a log-AR(1) process around a market-specific level between 5% and 40% per year. Markets belong to four asset classes (equities, bonds, currencies, commodities) and shocks are correlated within each class. Equity drifts and shocks have a common component so that bear markets are shared across equity markets, and bond drifts and shocks are negatively correlated with equity ones, a stylised flight to quality. The benchmark is the average of the eight equity markets.

# %%
def simulate_futures(n_markets, n_months, rng, drift_phi=0.95, drift_vol=0.0035, within_corr=0.5):
    classes = np.repeat(np.arange(4), n_markets // 4 + 1)[:n_markets]
    base_vol = rng.uniform(0.05, 0.40, n_markets) / np.sqrt(12)
    base_vol[classes == 0] = rng.uniform(0.14, 0.22, (classes == 0).sum()) / np.sqrt(12)
    mu = np.zeros(n_markets)
    log_v = np.zeros(n_markets)
    R = np.empty((n_months, n_markets))
    vol = np.empty((n_months, n_markets))
    for t in range(n_months):
        d = rng.normal(0, drift_vol, 4)
        d[1] = -0.6 * d[0] + 0.8 * d[1]                 # bond trends tend to oppose equity trends
        class_drift = d[classes]
        mu = drift_phi * mu + np.sqrt(1 - within_corr) * rng.normal(0, drift_vol, n_markets) \
            + np.sqrt(within_corr) * class_drift
        log_v = 0.9 * log_v + rng.normal(0, 0.15, n_markets)
        sig = base_vol * np.exp(log_v)
        z = rng.standard_normal(4)
        z[1] = -0.4 * z[0] + np.sqrt(1 - 0.16) * z[1]    # flight to quality in bond shocks
        common = z[classes]
        e = np.sqrt(within_corr) * common + np.sqrt(1 - within_corr) * rng.standard_normal(n_markets)
        R[t] = 0.002 * (classes == 0) + mu + sig * e      # small equity risk premium
        vol[t] = sig
    return R, vol, classes


R, true_vol, classes = simulate_futures(32, 600, rng)
returns = pd.DataFrame(R)
print("annualised volatility range:", (np.sqrt(12) * returns.std()).min().round(3), "-",
      (np.sqrt(12) * returns.std()).max().round(3))
print("average first-order autocorrelation:", returns.apply(lambda s: s.autocorr(1)).mean().round(3))

# %% [markdown]
# ## 2. Volatility-scaled time-series momentum
#
# The position in market $i$ for month $t+1$ is $\operatorname{sign}(r_{i,t-11:t}) \cdot \sigma^*/\hat\sigma_{it}$, where $\hat\sigma_{it}$ is an exponentially weighted estimate of volatility using information up to month $t$. We set $\sigma^* = 10\%$ per market and then scale the whole portfolio to 10% ex post volatility for comparison.

# %%
def ewma_vol(returns, halflife=6, min_periods=12):
    """Annualised EWMA volatility estimate available at the end of each month."""
    return np.sqrt(12 * (returns**2).ewm(halflife=halflife, min_periods=min_periods).mean())


def tsmom_returns(returns, lookback=12, target_vol=0.10, vol_estimate=None):
    """Monthly TSMOM returns per market (positions formed at t, applied to t+1)."""
    if vol_estimate is None:
        vol_estimate = ewma_vol(returns)
    signal = np.sign(returns.rolling(lookback).sum())
    position = signal * target_vol / vol_estimate
    return position.shift(1) * returns


def sharpe(x, k=12):
    x = pd.Series(x).dropna()
    return np.sqrt(k) * x.mean() / x.std(ddof=1)


def scale_to_vol(x, target=0.10):
    return x * target / (np.sqrt(12) * x.std())


per_market = tsmom_returns(returns).iloc[24:]
portfolio = scale_to_vol(per_market.mean(axis=1))
print(f"average single-market Sharpe ratio: {per_market.apply(sharpe).mean():.2f}")
print(f"diversified portfolio Sharpe ratio: {sharpe(portfolio):.2f}")
equity_index = returns.loc[:, classes == 0].mean(axis=1).iloc[24:]
print(f"equity index Sharpe ratio:          {sharpe(equity_index):.2f}")
print(f"correlation with equity index:      {np.corrcoef(portfolio, equity_index)[0, 1]:.2f}")

(1 + portfolio).cumprod().plot(label="TSMOM portfolio (10% vol)", logy=True)
(1 + scale_to_vol(equity_index)).cumprod().plot(label="equity index (10% vol)", logy=True)
plt.title("Cumulative returns")
plt.legend()
plt.show()

# %% [markdown]
# Diversification across 32 markets raises the Sharpe ratio well above that of the average single-market strategy, and the portfolio has low correlation with the equity index.
#
# ## 3. Look-back horizons

# %%
rows = {}
for lb in (1, 3, 6, 12, 24):
    pm = tsmom_returns(returns, lookback=lb).iloc[24:]
    rows[f"{lb} months"] = {"portfolio Sharpe": sharpe(pm.mean(axis=1)),
                            "avg market Sharpe": pm.apply(sharpe).mean()}
pd.DataFrame(rows).T

# %% [markdown]
# The best horizon depends on the persistence of drifts. In the simulation the drift has a half-life of about 13 months, so medium horizons work best. Very short look-backs are dominated by noise, while very long ones react too slowly to changes in trend.
#
# ## 4. The trend-following smile
#
# We aggregate to quarterly returns and plot the TSMOM portfolio against the equity index, then estimate the Treynor and Mazuy (1966) regression.

# %%
def to_quarterly(x):
    x = pd.Series(np.asarray(x))
    return ((1 + x).groupby(np.arange(len(x)) // 3).prod() - 1).to_numpy()


q_trend = to_quarterly(portfolio.values)
q_eq = to_quarterly(equity_index.values)
X = sm.add_constant(np.column_stack([q_eq, q_eq**2]))
tm = sm.OLS(q_trend, X).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
print(tm.summary(xname=["const", "equity", "equity^2"], yname="trend").tables[1])

grid = np.linspace(q_eq.min(), q_eq.max(), 100)
plt.scatter(q_eq, q_trend, s=10, alpha=0.6)
plt.plot(grid, tm.params[0] + tm.params[1] * grid + tm.params[2] * grid**2, "r")
plt.xlabel("equity index quarterly return")
plt.ylabel("TSMOM quarterly return")
plt.title("The smile of trend-following returns")
plt.show()

bins = pd.qcut(q_eq, 5, labels=["worst", "2", "3", "4", "best"])
pd.DataFrame({"equity": q_eq, "TSMOM": q_trend}).groupby(bins, observed=True).mean()

# %% [markdown]
# The quintile table shows the smile: trend-following earns most in the worst and best equity quarters and least in the middle. The coefficient on the squared equity return is positive, which is the convexity described by Fung and Hsieh (2001), but with 192 quarters it is estimated imprecisely. This is a useful reminder of Week 1: convexity is a property of a few extreme quarters, so long samples are needed to establish it statistically. In the simulation, as in reality, the effect is diluted because equities are only one of four asset classes in the portfolio.
#
# ## 5. The autocovariance decomposition
#
# For the linear strategy $\pi_{t+1} = r_t r_{t+1}$ the notes show $\E[\pi] = \rho\sigma^2 + \mu^2$. We check the identity market by market using sample moments.

# %%
def linear_trend_check(r):
    r = np.asarray(r)
    profit = np.mean(r[:-1] * r[1:])
    mu = r.mean()
    autocov = np.mean((r[:-1] - mu) * (r[1:] - mu))
    return profit, autocov + mu**2


check = pd.DataFrame([linear_trend_check(returns[c]) for c in returns.columns],
                     columns=["mean of r_t r_t+1", "autocov + mu^2"])
check.head(8)

# %%
plt.scatter(check.iloc[:, 1], check.iloc[:, 0])
lim = [check.values.min(), check.values.max()]
plt.plot(lim, lim, "k--")
plt.xlabel("autocovariance + mean squared")
plt.ylabel("average linear trend profit")
plt.title("Trend profits come from autocorrelation and drift")
plt.show()

# %% [markdown]
# ## 6. The value of volatility scaling
#
# We compare the TSMOM portfolio with a version that takes equal notional positions (sign only), and with a version that uses the true, unobservable volatility.

# %%
equal_notional = (np.sign(returns.rolling(12).sum()).shift(1) * returns).iloc[24:].mean(axis=1)
oracle = tsmom_returns(returns, vol_estimate=pd.DataFrame(np.sqrt(12) * true_vol)).iloc[24:].mean(axis=1)
comparison = pd.DataFrame({
    "Sharpe": [sharpe(equal_notional), sharpe(portfolio), sharpe(oracle)],
    "skewness (monthly)": [pd.Series(x).skew() for x in (equal_notional, portfolio, oracle)],
    "worst month (10% vol)": [scale_to_vol(pd.Series(x)).min() for x in (equal_notional, portfolio, oracle)],
}, index=["equal notional", "EWMA vol-scaled", "true vol-scaled"])
comparison

# %% [markdown]
# Equal notional positions concentrate risk in the most volatile markets and in high-volatility periods, which lowers the Sharpe ratio substantially. Scaling by an estimated volatility recovers a large part of the benefit available from knowing the true volatility. Compared at the same overall volatility, the worst months are of similar size across the three versions, so the gain from scaling comes mainly from a more even use of risk over time and across markets rather than from removing the left tail.
#
# ## Exercises
#
# 1. Reduce the drift persistence to 0.7 and recompute Section 3. How does the optimal look-back change?
# 2. Replace the sign signal with a continuous signal, the twelve-month return divided by its volatility and capped at $\pm 2$. Compare Sharpe ratios and turnover.
# 3. Simulate a sudden equity crash of $-25\%$ in one month after a steady rise and inspect the TSMOM return in that month. Relate the result to the discussion of crisis alpha in the notes.
