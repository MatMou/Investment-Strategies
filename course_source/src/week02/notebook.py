# %% [markdown]
# # Week 2 worked examples: passive investing and the arithmetic of active management
#
# *Investment Strategies: Theory, Evidence and Implementation*
#
# This notebook illustrates four results from the Week 2 notes with simulated data: (1) the arithmetic of active management of Sharpe (1991), (2) the compounding of fees, (3) the tracking error of sampled and optimised index replication, and (4) the argument of Arnott, Hsu and Moore (2005) that capitalisation weighting overweights overpriced stocks when prices contain transitory noise. A final section reproduces the luck-versus-skill logic of Fama and French (2010).

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(seed=7)
plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# %% [markdown]
# ## 1. The arithmetic of active management
#
# We simulate a market of 500 stocks over one year. Passive investors hold capitalisation weights. Active investors are 200 managers whose portfolios deviate randomly from the market, scaled so that together they hold exactly the part of the market not held by passive investors. The value-weighted average active return must equal the market return before costs.

# %%
def simulate_stock_returns(n_stocks, market_vol, idio_vol, rng, mean=0.07):
    """One-period returns from a one-factor model with unit betas."""
    market = rng.normal(mean, market_vol)
    return market + rng.normal(0, idio_vol, n_stocks)


def random_active_holdings(market_value, n_managers, active_share, rng, dispersion=0.8):
    """Random active holdings that sum, across managers, to active_share of each stock."""
    tilt = rng.lognormal(0.0, dispersion, size=(n_managers, market_value.size))
    holdings = tilt * market_value
    holdings *= (active_share * market_value) / holdings.sum(axis=0)
    return holdings


n_stocks, n_managers, active_share = 500, 200, 0.4
mv = rng.lognormal(0, 1.5, n_stocks)
r = simulate_stock_returns(n_stocks, 0.16, 0.35, rng)
w_mkt = mv / mv.sum()
holdings = random_active_holdings(mv, n_managers, active_share, rng)

manager_aum = holdings.sum(axis=1)
manager_ret = holdings @ r / manager_aum
market_ret = w_mkt @ r
avg_active = np.sum(manager_aum * manager_ret) / manager_aum.sum()
cost = 0.012

print(f"market return:                         {market_ret:.4%}")
print(f"value-weighted active return (gross):  {avg_active:.4%}")
print(f"share of managers beating the market:  {(manager_ret > market_ret).mean():.1%} gross, "
      f"{(manager_ret - cost > market_ret - 0.0005).mean():.1%} net")

plt.hist(manager_ret - market_ret, bins=40, alpha=0.6, label="gross")
plt.hist(manager_ret - cost - (market_ret - 0.0005), bins=40, alpha=0.6, label="net of costs")
plt.axvline(0, color="k")
plt.title("Active returns relative to the passive investor")
plt.xlabel("active return")
plt.legend()
plt.show()

# %% [markdown]
# The identity holds exactly, whatever the random draw. Many individual managers beat the market before costs, but costs shift the whole distribution to the left, and the money-weighted average active manager must lag the passive investor by the cost difference.

# %% [markdown]
# ## 2. Fees over long horizons

# %%
def terminal_wealth(initial, gross_return, fee, years):
    """Wealth after compounding a constant net return."""
    return initial * (1 + gross_return - fee) ** np.arange(years + 1)


years = 40
fees = [0.0005, 0.0025, 0.0075, 0.015]
for f in fees:
    plt.plot(terminal_wealth(100_000, 0.06, f, years), label=f"fee {f:.2%}")
plt.title("Growth of 100,000 at a 6% gross return")
plt.xlabel("years")
plt.ylabel("wealth")
plt.legend()
plt.show()

table = pd.DataFrame({f"{f:.2%}": [1 - ((1.06 - f) / 1.06) ** T for T in (10, 20, 30, 40)] for f in fees},
                     index=["10y", "20y", "30y", "40y"])
table.index.name = "share of wealth lost"
table

# %% [markdown]
# ## 3. Index replication and tracking error
#
# We build a market of 300 stocks with a four-factor covariance structure, $\Sigma = BFB' + D$, and compare two ways of tracking the capitalisation-weighted index with a limited number of holdings:
#
# * **largest-n**: hold the $n$ largest stocks with their index weights scaled to sum to one;
# * **optimised**: hold the same $n$ stocks with weights that minimise ex ante tracking error $(w-b)'\Sigma(w-b)$ subject to $\sum w = 1$.
#
# The optimised weights have a closed form. With $S$ the set of held stocks, the first-order condition gives $w_S = \Sigma_{SS}^{-1}\left[(\Sigma b)_S + \lambda \mathbf{1}\right]$, and $\lambda$ is chosen so that the weights sum to one.

# %%
def factor_covariance(n_stocks, n_factors, rng, factor_vol=0.08, idio_low=0.15, idio_high=0.45):
    """Covariance matrix from a linear factor model, with exposures and idiosyncratic risk."""
    B = rng.normal(0, 1, size=(n_stocks, n_factors))
    B[:, 0] = rng.normal(1, 0.3, n_stocks)            # market factor
    F = np.diag(np.r_[0.16**2, np.full(n_factors - 1, factor_vol**2)])
    D = np.diag(rng.uniform(idio_low, idio_high, n_stocks) ** 2)
    return B @ F @ B.T + D


def tracking_error(w, b, cov):
    a = w - b
    return np.sqrt(a @ cov @ a)


def min_te_weights(b, cov, held):
    """Weights on the held stocks that minimise tracking error with full investment."""
    S = np.asarray(held)
    cov_ss = cov[np.ix_(S, S)]
    target = (cov @ b)[S]
    inv_target = np.linalg.solve(cov_ss, target)
    inv_ones = np.linalg.solve(cov_ss, np.ones(S.size))
    lam = (1 - inv_target.sum()) / inv_ones.sum()
    w = np.zeros_like(b)
    w[S] = inv_target + lam * inv_ones
    return w


N = 300
cov = factor_covariance(N, 4, rng)
cap = rng.lognormal(0, 1.4, N)
b = cap / cap.sum()
order = np.argsort(-b)

rows = []
for n in (10, 20, 40, 80, 150, 300):
    held = order[:n]
    w_large = np.zeros(N)
    w_large[held] = b[held] / b[held].sum()
    w_opt = min_te_weights(b, cov, held)
    rows.append({"holdings": n, "index weight held": b[held].sum(),
                 "TE largest-n": tracking_error(w_large, b, cov),
                 "TE optimised": tracking_error(w_opt, b, cov)})
te_table = pd.DataFrame(rows).set_index("holdings")
te_table

# %%
te_table[["TE largest-n", "TE optimised"]].plot(marker="o", logx=True)
plt.ylabel("ex ante tracking error")
plt.title("Tracking error against number of holdings")
plt.show()

# %% [markdown]
# Optimisation reduces tracking error substantially for small portfolios because it uses the factor structure: the held stocks are combined so as to reproduce the factor exposures of the omitted ones. The remaining tracking error comes from idiosyncratic risk of the omitted stocks, which cannot be hedged without holding them.
#
# The ex ante figures rely on a known covariance matrix. The next cell checks the realised tracking error over 60 simulated months.

# %%
def simulate_returns_from_cov(cov, n_periods, rng, mean=0.0):
    L = np.linalg.cholesky(cov / 12)
    return mean + rng.normal(size=(n_periods, cov.shape[0])) @ L.T


R = simulate_returns_from_cov(cov, 60, rng, mean=0.006)
for n in (20, 80):
    held = order[:n]
    w_opt = min_te_weights(b, cov, held)
    active = R @ (w_opt - b)
    print(f"n = {n:3d}: realised annual TE = {np.sqrt(12) * active.std(ddof=1):.4f}, "
          f"ex ante = {tracking_error(w_opt, b, cov):.4f}")

# %% [markdown]
# ## 4. Capitalisation, equal and fundamental weighting with noisy prices
#
# Following the argument of Arnott, Hsu and Moore (2005), let each stock have a log fundamental value $f_{it}$ that follows a random walk, and let its log price be $p_{it} = f_{it} + u_{it}$, where the pricing error $u_{it}$ is a stationary AR(1) process. Expected returns are therefore higher for stocks whose price is temporarily below fundamental value. A capitalisation-weighted index puts more weight on overpriced stocks; an index weighted by fundamentals (for example sales) does not.

# %%
def simulate_noisy_prices(n_stocks, n_months, rng, drift=0.006, f_vol=0.06, phi=0.97, u_vol=0.04, m_vol=0.045):
    """Log fundamentals (random walk with a common shock) and log prices with AR(1) pricing errors."""
    f = np.zeros((n_months + 1, n_stocks))
    u = np.zeros((n_months + 1, n_stocks))
    f[0] = rng.normal(0, 1, n_stocks)
    u[0] = rng.normal(0, u_vol / np.sqrt(1 - phi**2), n_stocks)
    for t in range(1, n_months + 1):
        f[t] = f[t - 1] + drift + rng.normal(0, m_vol) + rng.normal(0, f_vol, n_stocks)
        u[t] = phi * u[t - 1] + rng.normal(0, u_vol, n_stocks)
    return f, f + u


def index_returns(weights, prices):
    """Monthly index returns given weights set at the start of each month."""
    gross = np.exp(np.diff(prices, axis=0))
    return np.sum(weights[:-1] * (gross - 1), axis=1)


def turnover(weights, prices):
    """Average one-way monthly turnover implied by rebalancing to target weights."""
    gross = np.exp(np.diff(prices, axis=0))
    drifted = weights[:-1] * gross
    drifted /= drifted.sum(axis=1, keepdims=True)
    return 0.5 * np.abs(weights[1:] - drifted).sum(axis=1).mean()


f, p = simulate_noisy_prices(400, 360, rng)
w_cap = np.exp(p) / np.exp(p).sum(axis=1, keepdims=True)
w_fund = np.exp(f) / np.exp(f).sum(axis=1, keepdims=True)
w_eq = np.full_like(p, 1 / p.shape[1])

results = {}
for name, w in {"capitalisation": w_cap, "fundamental": w_fund, "equal": w_eq}.items():
    ret = index_returns(w, p)
    results[name] = {"mean (annual)": 12 * ret.mean(), "vol (annual)": np.sqrt(12) * ret.std(),
                     "mean/vol": np.sqrt(12) * ret.mean() / ret.std(),
                     "monthly turnover": turnover(w, p)}
pd.DataFrame(results).T

# %% [markdown]
# Capitalisation weighting has the lowest turnover (zero, since its weights drift with prices) but also the lowest return, because its weights are positively correlated with pricing errors. Fundamental weighting earns more because its weights are independent of the noise. Equal weighting also beats capitalisation weighting, because its weights are likewise independent of the pricing errors, but it has the highest turnover. Its ranking relative to fundamental weighting depends on the parameters and the draw; in real markets equal weighting also carries a small-size tilt and higher trading costs. Whether this gain survives in real markets depends on the size of pricing errors relative to the value premium and on trading costs, which is why Week 5 interprets fundamental indices as a value tilt.
#
# ## 5. Luck versus skill
#
# We simulate 1,000 managers over ten years, of whom 30 have a true information ratio of 0.5. We compare the cross-section of $t$-statistics with a bootstrap null in which every manager's alpha is set to zero, following the logic of Fama and French (2010).

# %%
def manager_tstats(alphas_annual, te_annual, years, rng):
    """t-statistics of mean active return for each manager."""
    n = 12 * years
    active = rng.normal(alphas_annual / 12, te_annual / np.sqrt(12), size=(n, alphas_annual.size))
    return active.mean(axis=0) / (active.std(axis=0, ddof=1) / np.sqrt(n)), active


def bootstrap_null_tstats(active, n_boot, rng):
    """Bootstrap t-statistics after removing each manager's sample mean."""
    demeaned = active - active.mean(axis=0)
    n = active.shape[0]
    out = np.empty((n_boot, active.shape[1]))
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        s = demeaned[idx]
        out[k] = s.mean(axis=0) / (s.std(axis=0, ddof=1) / np.sqrt(n))
    return out


te = 0.05
alphas = np.r_[np.zeros(970), np.full(30, 0.5 * te)]
t_obs, active = manager_tstats(alphas, te, 10, rng)
t_null = bootstrap_null_tstats(active, 200, rng)

pct = [90, 95, 97.5, 99]
comparison = pd.DataFrame({
    "actual": np.percentile(t_obs, pct),
    "bootstrap null (average)": [np.mean(np.percentile(t_null, q, axis=1)) for q in pct],
}, index=[f"{q}th percentile" for q in pct])
print(f"managers with t > 2: {(t_obs > 2).sum()}, of which skilled: {(t_obs[970:] > 2).sum()}")
comparison

# %% [markdown]
# The actual right tail is only slightly fatter than the bootstrap null, even though 3% of managers are genuinely skilled. Most managers with $t > 2$ are lucky, as computed analytically in Problem Set 2.
#
# ## Exercises
#
# 1. In Section 3, replace the largest-$n$ selection with a random selection of $n$ stocks. How much does optimisation recover?
# 2. In Section 4, set the AR(1) coefficient of the pricing error to 0.995. How does the advantage of fundamental weighting change, and why?
# 3. In Section 5, raise the share of skilled managers to 10% and recompute the comparison of percentiles.
