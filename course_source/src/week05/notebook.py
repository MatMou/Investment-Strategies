# %% [markdown]
# # Week 5 worked examples: systematic factor strategies
#
# *Investment Strategies: Theory, Evidence and Implementation*
#
# We simulate a stock market in which expected returns depend on two characteristics, value and profitability, through exposures to priced factors, while a third characteristic, size, carries no premium. On these data we (1) build quintile sorts and Fama and French (1993) style long-short factors, (2) run time-series regressions with a GRS test (Gibbons, Ross and Shanken, 1989), (3) run Fama and MacBeth (1973) regressions, and (4) simulate a factor-mining exercise to illustrate the multiple-testing problem of Harvey, Liu and Zhu (2016).

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats

rng = np.random.default_rng(seed=5)
plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# %% [markdown]
# ## 1. A simulated cross-section with priced characteristics
#
# Monthly excess returns are generated as
# $$R^e_{it} = \beta_i\, m_t + v_{i,t-1}\,(\lambda_v + f^v_t) + q_{i,t-1}\,(\lambda_q + f^q_t) + \varepsilon_{it},$$
# where $m_t$ is the market factor, $v$ and $q$ are standardised value and profitability characteristics that evolve slowly over time, and $f^v_t$, $f^q_t$ are mean-zero factor shocks. A stock's exposure to the value and profitability shocks is its characteristic, so the premia $\lambda_v$ and $\lambda_q$ are compensation for factor risk. Size $s_{it}$ is persistent and observable but does not affect expected returns.

# %%
def standardise(x):
    return (x - x.mean()) / x.std()


def simulate_market(n_stocks, n_months, rng, lam_v=0.0030, lam_q=0.0025, phi=0.98):
    """Simulate characteristics, factor shocks and stock excess returns."""
    beta = rng.normal(1.0, 0.25, n_stocks)
    v = rng.standard_normal(n_stocks)
    u = rng.standard_normal(n_stocks)                 # driver of profitability unrelated to value
    s = rng.standard_normal(n_stocks)
    out = {"ret": np.empty((n_months, n_stocks)), "v": np.empty((n_months, n_stocks)),
           "q": np.empty((n_months, n_stocks)), "size": np.empty((n_months, n_stocks)),
           "beta": beta, "mkt": np.empty(n_months)}
    for t in range(n_months):
        q = -0.3 * v + np.sqrt(0.91) * u               # value and profitability negatively related
        out["v"][t], out["q"][t], out["size"][t] = standardise(v), standardise(q), standardise(s)
        m = rng.normal(0.005, 0.045)
        fv, fq = rng.normal(0, 0.010), rng.normal(0, 0.009)
        eps = rng.normal(0, 0.09, n_stocks)
        out["ret"][t] = beta * m + out["v"][t] * (lam_v + fv) + out["q"][t] * (lam_q + fq) + eps
        out["mkt"][t] = beta.mean() * m
        v = phi * v + np.sqrt(1 - phi**2) * rng.standard_normal(n_stocks)
        u = phi * u + np.sqrt(1 - phi**2) * rng.standard_normal(n_stocks)
        s = 0.995 * s + np.sqrt(1 - 0.995**2) * rng.standard_normal(n_stocks)
    return out


data = simulate_market(1000, 360, rng)
print({k: v.shape for k, v in data.items()})

# %% [markdown]
# ## 2. Portfolio sorts and long-short factors

# %%
def quantile_sort_returns(ret, char, n_groups=5):
    """Equal-weighted returns of portfolios sorted each period on a lagged characteristic."""
    T = ret.shape[0]
    out = np.empty((T, n_groups))
    for t in range(T):
        groups = pd.qcut(char[t], n_groups, labels=False)
        out[t] = [ret[t, groups == g].mean() for g in range(n_groups)]
    return out


def double_sort_factor(ret, char, size):
    """Fama-French style 2x3 factor: average of high minus average of low across size halves."""
    T = ret.shape[0]
    f = np.empty(T)
    for t in range(T):
        small = size[t] <= np.median(size[t])
        lo, hi = np.percentile(char[t], [30, 70])
        legs = []
        for half in (small, ~small):
            legs.append(ret[t, half & (char[t] >= hi)].mean() - ret[t, half & (char[t] <= lo)].mean())
        f[t] = np.mean(legs)
    return f


def sharpe(x, k=12):
    return np.sqrt(k) * x.mean() / x.std(ddof=1)


q_v = quantile_sort_returns(data["ret"], data["v"])
q_s = quantile_sort_returns(data["ret"], data["size"])
sorts = pd.DataFrame({"value sort": 12 * q_v.mean(axis=0), "size sort": 12 * q_s.mean(axis=0)},
                     index=[f"Q{i + 1}" for i in range(5)])
sorts.loc["Q5 - Q1"] = sorts.loc["Q5"] - sorts.loc["Q1"]
sorts

# %%
HML = double_sort_factor(data["ret"], data["v"], data["size"])
RMW = double_sort_factor(data["ret"], data["q"], data["size"])
SMB = np.array([data["ret"][t, data["size"][t] <= np.median(data["size"][t])].mean()
                - data["ret"][t, data["size"][t] > np.median(data["size"][t])].mean() for t in range(360)])
MKT = data["mkt"]
factors = pd.DataFrame({"MKT": MKT, "SMB": SMB, "HML": HML, "RMW": RMW})
pd.DataFrame({"mean (annual)": 12 * factors.mean(), "vol (annual)": np.sqrt(12) * factors.std(),
              "Sharpe": factors.apply(sharpe), "t-stat": factors.mean() / factors.std() * np.sqrt(360)})

# %%
factors.corr()

# %%
(1 + factors[["HML", "RMW", "SMB"]]).cumprod().plot()
plt.title("Cumulative returns of simulated long-short factors")
plt.show()

# %% [markdown]
# HML and RMW earn significant premia and are negatively correlated, because value and profitability are negatively related in the simulated cross-section, as they are in real data (Novy-Marx, 2013). SMB earns nothing, as designed.
#
# ## 3. Time-series regressions and the GRS test
#
# We use ten decile portfolios sorted on value as test assets and ask whether (a) the CAPM and (b) a model with MKT, HML and RMW explain their average returns. The GRS statistic is
# $$F = \frac{T-N-K}{N}\,\frac{\hat\alpha'\hat\Sigma^{-1}\hat\alpha}{1+\bar f'\hat\Omega^{-1}\bar f} \sim F(N,\, T-N-K),$$
# where $\hat\Sigma$ is the residual covariance matrix and $\hat\Omega$ the factor covariance matrix.

# %%
def time_series_alphas(test_assets, factor_matrix):
    """OLS alphas, t-statistics and residuals of each test asset on the factors."""
    X = sm.add_constant(factor_matrix)
    fits = [sm.OLS(test_assets[:, j], X).fit() for j in range(test_assets.shape[1])]
    alphas = np.array([f.params[0] for f in fits])
    tstats = np.array([f.tvalues[0] for f in fits])
    resid = np.column_stack([f.resid for f in fits])
    return alphas, tstats, resid


def grs_test(alphas, resid, factor_matrix):
    T, N = resid.shape
    F = np.atleast_2d(factor_matrix.T).T
    K = F.shape[1]
    sigma = resid.T @ resid / (T - K - 1)
    fbar = F.mean(axis=0)
    omega = np.atleast_2d(np.cov(F, rowvar=False))
    stat = (T - N - K) / N * (alphas @ np.linalg.solve(sigma, alphas)) / (1 + fbar @ np.linalg.solve(omega, fbar))
    return stat, 1 - stats.f.cdf(stat, N, T - N - K)


deciles = quantile_sort_returns(data["ret"], data["v"], 10)
rows = {}
for name, fm in {"CAPM": factors[["MKT"]].values, "MKT+HML+RMW": factors[["MKT", "HML", "RMW"]].values}.items():
    a, t, e = time_series_alphas(deciles, fm)
    F, p = grs_test(a, e, fm)
    rows[name] = {"mean |alpha| (annual)": 12 * np.abs(a).mean(), "max |t|": np.abs(t).max(), "GRS F": F, "p-value": p}
pd.DataFrame(rows).T

# %% [markdown]
# The CAPM is rejected at the 5% level because the value premium is not related to market beta. The three-factor model is not rejected: the factor loadings explain the spread in average returns across deciles.
#
# ## 4. Fama-MacBeth regressions
#
# Each month we regress returns on the lagged characteristics and average the slopes. The true slopes on value and profitability are the premia $\lambda_v = 0.30\%$ and $\lambda_q = 0.25\%$ per month, and zero for size.

# %%
def fama_macbeth(ret, chars, nw_lags=0):
    """Fama-MacBeth slopes with optional Newey-West standard errors on the slope series."""
    T = ret.shape[0]
    slopes = np.empty((T, len(chars) + 1))
    for t in range(T):
        X = sm.add_constant(np.column_stack([c[t] for c in chars]))
        slopes[t] = np.linalg.lstsq(X, ret[t], rcond=None)[0]
    mean = slopes.mean(axis=0)
    if nw_lags == 0:
        se = slopes.std(axis=0, ddof=1) / np.sqrt(T)
    else:
        se = np.array([np.sqrt(sm.OLS(slopes[:, j], np.ones(T)).fit(
            cov_type="HAC", cov_kwds={"maxlags": nw_lags}).cov_params()[0, 0]) for j in range(slopes.shape[1])])
    return pd.DataFrame({"slope": mean, "se": se, "t": mean / se},
                        index=["const"] + [f"char {i}" for i in range(len(chars))]), slopes


fm_table, fm_slopes = fama_macbeth(data["ret"], [data["v"], data["q"], data["size"]], nw_lags=3)
fm_table.index = ["intercept", "value", "profitability", "size"]
fm_table

# %% [markdown]
# The estimates are close to the true premia and the size slope is insignificant. The intercept absorbs the average market return. Because each monthly slope is the return on a characteristic-mimicking portfolio, the Fama-MacBeth slope series can be studied like any factor return.
#
# ## 5. Factor mining and false discoveries
#
# We now generate 500 random characteristics that are unrelated to returns, sort on each, and record the $t$-statistic of the quintile spread. Under the null, about 5% should exceed 1.96 in absolute value.

# %%
def mine_random_factors(ret, n_candidates, rng, n_groups=5, persistence=0.95):
    """t-statistics of long-short quintile spreads on random persistent characteristics."""
    T, N = ret.shape
    tstats = np.empty(n_candidates)
    for k in range(n_candidates):
        c = rng.standard_normal(N)
        spread = np.empty(T)
        for t in range(T):
            ranks = np.argsort(np.argsort(c))
            top, bottom = ranks >= N * (n_groups - 1) / n_groups, ranks < N / n_groups
            spread[t] = ret[t, top].mean() - ret[t, bottom].mean()
            c = persistence * c + np.sqrt(1 - persistence**2) * rng.standard_normal(N)
        tstats[k] = spread.mean() / spread.std(ddof=1) * np.sqrt(T)
    return tstats


ret_sub = data["ret"][:240, :500]
t_random = mine_random_factors(ret_sub, 500, rng)
print(f"share |t| > 1.96: {(np.abs(t_random) > 1.96).mean():.3f}")
print(f"share |t| > 3.00: {(np.abs(t_random) > 3.00).mean():.3f}")
print(f"largest |t|:      {np.abs(t_random).max():.2f}")

plt.hist(t_random, bins=40, density=True, alpha=0.7)
xs = np.linspace(-4, 4, 200)
plt.plot(xs, stats.norm.pdf(xs), "k--", label="N(0,1)")
for c in (-1.96, 1.96):
    plt.axvline(c, color="grey", ls=":")
for c in (-3, 3):
    plt.axvline(c, color="red", ls=":")
plt.title("t-statistics of 500 spurious factors")
plt.legend()
plt.show()

# %% [markdown]
# About one in twenty random characteristics passes the conventional test, and the best one looks impressive. A researcher who reports only the winner commits the error that Harvey, Liu and Zhu (2016) warn against. The threshold of 3 removes nearly all of these false discoveries at the cost of lower power for genuine factors.
#
# ## 6. Combining value and profitability
#
# Finally, we combine HML and RMW with equal volatility weights and compare the Sharpe ratios with the formula $S\sqrt{2/(1+\rho)}$ from the notes, which applies exactly when the two Sharpe ratios are equal.

# %%
def vol_scaled(x, target=0.10 / np.sqrt(12)):
    return x * target / x.std()


hml_s, rmw_s = vol_scaled(HML), vol_scaled(RMW)
combo = 0.5 * (hml_s + rmw_s)
rho = np.corrcoef(hml_s, rmw_s)[0, 1]
print(f"Sharpe HML {sharpe(hml_s):.2f}, RMW {sharpe(rmw_s):.2f}, correlation {rho:.2f}")
print(f"Sharpe of 50/50 combination: {sharpe(combo):.2f}")
print(f"formula with average S:      {np.mean([sharpe(hml_s), sharpe(rmw_s)]) * np.sqrt(2 / (1 + rho)):.2f}")

# %% [markdown]
# ## Exercises
#
# 1. Make the value premium a mispricing rather than a risk premium by removing the factor shock $f^v_t$ from the return equation. Which results in Sections 2 to 4 change?
# 2. Value-weight the sorted portfolios with a simulated market capitalisation that is correlated with size, and compare the factor premia with the equal-weighted ones.
# 3. In Section 5, increase the number of candidate characteristics to 2,000 and report the 99th percentile of $|t|$. How does it compare with the Bonferroni critical value?
