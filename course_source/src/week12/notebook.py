# %% [markdown]
# # Week 12 worked examples: strategic and tactical asset allocation
#
# *Investment Strategies: Theory, Evidence and Implementation*
#
# The notebook (1) shows how unstable mean-variance portfolios are when inputs are estimated (Michaud, 1989) and how Ledoit and Wolf (2004) shrinkage and the $1/N$ rule (DeMiguel, Garlappi and Uppal, 2009) compare out of sample, (2) implements the Black and Litterman (1992) model, (3) builds an equal-risk-contribution portfolio (Maillard, Roncalli and Teïletche, 2010) and compares it with 60/40, (4) simulates the buy-and-hold, constant-mix and CPPI rules of Perold and Sharpe (1988), (5) carries out a Brinson attribution, and (6) combines simulated returns of the strategy families of the course into a risk-budgeted portfolio.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

rng = np.random.default_rng(seed=12)
plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# %% [markdown]
# ## 1. Estimation error in mean-variance optimisation
#
# Six asset classes have known expected excess returns and covariances. We draw 120 months of returns, estimate the inputs, and form the tangency portfolio, repeating the exercise 500 times. We compare the dispersion of the estimated weights with the true optimal weights, and the true Sharpe ratio achieved by four rules: sample mean-variance, mean-variance with Ledoit-Wolf shrinkage of the covariance and of the means towards their grand average, minimum variance, and $1/N$.

# %%
assets = ["US equity", "Intl equity", "EM equity", "Govt bonds", "Credit", "Commodities"]
mu_true = np.array([0.055, 0.050, 0.065, 0.015, 0.025, 0.030])
vol = np.array([0.16, 0.17, 0.23, 0.05, 0.07, 0.20])
corr = np.array([[1.0, 0.85, 0.75, -0.2, 0.5, 0.3],
                 [0.85, 1.0, 0.8, -0.15, 0.5, 0.35],
                 [0.75, 0.8, 1.0, -0.1, 0.55, 0.4],
                 [-0.2, -0.15, -0.1, 1.0, 0.4, -0.1],
                 [0.5, 0.5, 0.55, 0.4, 1.0, 0.2],
                 [0.3, 0.35, 0.4, -0.1, 0.2, 1.0]])
sigma_true = np.outer(vol, vol) * corr


def tangency(mu, sigma):
    raw = np.linalg.solve(sigma, mu)
    return raw / raw.sum()


def min_variance(sigma):
    raw = np.linalg.solve(sigma, np.ones(len(sigma)))
    return raw / raw.sum()


def ledoit_wolf_constant_corr(returns):
    """Ledoit-Wolf shrinkage towards a constant-correlation target (simplified intensity estimate)."""
    T, N = returns.shape
    X = returns - returns.mean(axis=0)
    S = X.T @ X / T
    sd = np.sqrt(np.diag(S))
    rbar = (np.sum(S / np.outer(sd, sd)) - N) / (N * (N - 1))
    F = rbar * np.outer(sd, sd)
    np.fill_diagonal(F, np.diag(S))
    pi_mat = (X**2).T @ (X**2) / T - S**2
    pi_hat = pi_mat.sum()
    gamma_hat = np.sum((F - S) ** 2)
    delta = np.clip((pi_hat / gamma_hat) / T, 0, 1)
    return delta * F + (1 - delta) * S, delta


def true_sharpe(w):
    return w @ mu_true / np.sqrt(w @ sigma_true @ w)


w_opt = tangency(mu_true, sigma_true)
results, weights_sample = {k: [] for k in ["sample MV", "shrunk MV", "min variance", "1/N"]}, []
for _ in range(500):
    R = rng.multivariate_normal(mu_true / 12, sigma_true / 12, 120)
    mu_hat, S_hat = 12 * R.mean(axis=0), 12 * np.cov(R, rowvar=False)
    S_lw, _ = ledoit_wolf_constant_corr(R)
    mu_shrunk = 0.5 * mu_hat + 0.5 * mu_hat.mean()
    w_s = tangency(mu_hat, S_hat)
    weights_sample.append(w_s)
    for name, w in {"sample MV": w_s, "shrunk MV": tangency(mu_shrunk, 12 * S_lw),
                    "min variance": min_variance(S_hat), "1/N": np.full(6, 1 / 6)}.items():
        results[name].append(true_sharpe(w))

weights_sample = np.array(weights_sample)
print(f"true optimal Sharpe ratio: {true_sharpe(w_opt):.3f}")
pd.DataFrame({"mean true Sharpe": {k: np.mean(v) for k, v in results.items()},
              "5th percentile": {k: np.percentile(v, 5) for k, v in results.items()}})

# %%
fig, ax = plt.subplots(figsize=(9, 4))
ax.boxplot([np.clip(weights_sample[:, i], -3, 3) for i in range(6)], showfliers=False)
ax.set_xticks(range(1, 7), assets, rotation=20)
ax.scatter(range(1, 7), w_opt, color="red", zorder=3, label="true optimal weight")
ax.axhline(0, color="k", lw=0.5)
ax.set_title("Sample tangency weights across 500 ten-year samples")
ax.legend()
plt.show()

# %% [markdown]
# Sample tangency weights vary enormously from sample to sample, and the true Sharpe ratio they achieve is on average far below the optimum and sometimes negative. Shrinkage recovers much of the loss, and the simple $1/N$ and minimum-variance rules are competitive, which is the finding of DeMiguel, Garlappi and Uppal (2009).
#
# ## 2. The Black-Litterman model
#
# We take market weights for the six asset classes, back out equilibrium returns $\Pi = \gamma\Sigma w_{\text{mkt}}$, and add two views: emerging equities will outperform US equities by 3% (moderate confidence), and commodities will return 1% (high confidence).

# %%
def black_litterman(sigma, w_mkt, gamma, P, q, omega, tau=0.05):
    pi = gamma * sigma @ w_mkt
    middle = np.linalg.inv(P @ (tau * sigma) @ P.T + omega)
    mu_bl = pi + tau * sigma @ P.T @ middle @ (q - P @ pi)
    return pi, mu_bl


w_mkt = np.array([0.35, 0.20, 0.07, 0.25, 0.10, 0.03])
P = np.array([[-1, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 1]], dtype=float)
q = np.array([0.03, 0.01])
tau = 0.05
omega = np.diag([P[0] @ (tau * sigma_true) @ P[0], 0.25 * P[1] @ (tau * sigma_true) @ P[1]])
gamma = 3.0
pi, mu_bl = black_litterman(sigma_true, w_mkt, gamma, P, q, omega, tau)
w_bl = np.linalg.solve(gamma * sigma_true, mu_bl)     # not normalised: the remainder is held in cash
pd.DataFrame({"market weight": w_mkt, "equilibrium return": pi, "BL return": mu_bl, "BL weight": w_bl,
              "change": w_bl - w_mkt}, index=assets)

# %% [markdown]
# Without views, $(\gamma\Sigma)^{-1}\Pi$ reproduces the market weights exactly. With views, the posterior tilts towards emerging equities and away from US equities, and away from commodities, while international equities, bonds and credit keep exactly their market weights. This is a general property of the model: the optimal Black-Litterman portfolio equals the market portfolio plus a combination of the view portfolios (the rows of $P$), with weights that grow with the confidence in each view. The allocation is therefore stable and easy to interpret. The weights are not rescaled to sum to one; the remainder, created by the short commodity view, is held in cash.
#
# ## 3. Risk parity versus 60/40
#
# We solve for equal risk contributions across the six asset classes by minimising the dispersion of risk contributions, and compare with a 60/40 portfolio (60% split between the three equity classes in proportion to market weights, 40% in government bonds).

# %%
def risk_contributions(w, sigma):
    port_vol = np.sqrt(w @ sigma @ w)
    return w * (sigma @ w) / port_vol


def equal_risk_contribution(sigma):
    n = len(sigma)
    objective = lambda w: np.sum((risk_contributions(w, sigma) - np.sqrt(w @ sigma @ w) / n) ** 2)
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    res = minimize(objective, np.full(n, 1 / n), bounds=[(0, 1)] * n, constraints=cons, tol=1e-14)
    return res.x


w_rp = equal_risk_contribution(sigma_true)
eq_part = w_mkt[:3] / w_mkt[:3].sum()
w_6040 = np.r_[0.6 * eq_part, 0.4, 0.0, 0.0]

table = pd.DataFrame({
    "RP weight": w_rp, "RP risk share": risk_contributions(w_rp, sigma_true) / np.sqrt(w_rp @ sigma_true @ w_rp),
    "60/40 weight": w_6040, "60/40 risk share": risk_contributions(w_6040, sigma_true) / np.sqrt(w_6040 @ sigma_true @ w_6040)},
    index=assets)
table

# %%
def port_stats(w, target_vol=None):
    v = np.sqrt(w @ sigma_true @ w)
    lev = 1.0 if target_vol is None else target_vol / v
    return {"leverage": lev, "expected excess return": lev * w @ mu_true, "volatility": lev * v,
            "Sharpe": w @ mu_true / v}


pd.DataFrame({"60/40": port_stats(w_6040), "risk parity (unlevered)": port_stats(w_rp),
              "risk parity (levered to 60/40 vol)": port_stats(w_rp, np.sqrt(w_6040 @ sigma_true @ w_6040))}).T

# %% [markdown]
# Almost all of the 60/40 portfolio's risk comes from equities. Risk parity spreads risk evenly, has a higher Sharpe ratio under these assumptions (which embed the low-risk premium argued by Asness, Frazzini and Pedersen, 2012), and must be levered to match the 60/40 volatility.
#
# ## 4. Buy-and-hold, constant mix and CPPI
#
# We simulate 10,000 five-year monthly paths for a stock index with zero expected excess return, so that only the path matters, in two regimes: one trending (autocorrelation 0.3) and one mean-reverting (autocorrelation $-0.3$). We compare three rules starting from 50% in stocks: buy-and-hold, monthly rebalancing to 50/50, and CPPI with a floor of 80% of initial wealth and multiplier 3.

# %%
def simulate_paths(n_paths, n_months, rng, rho, mu=0.006, vol=0.045):
    eps = rng.normal(0, vol, (n_paths, n_months))
    r = np.empty_like(eps)
    r[:, 0] = mu + eps[:, 0]
    for t in range(1, n_months):
        r[:, t] = mu + rho * (r[:, t - 1] - mu) + np.sqrt(1 - rho**2) * eps[:, t]
    return r


def run_rules(r, floor=0.8, multiplier=3.0):
    n_paths, n_months = r.shape
    bh = 0.5 * np.prod(1 + r, axis=1) + 0.5
    cm = np.prod(1 + 0.5 * r, axis=1)
    wealth = np.ones(n_paths)
    for t in range(n_months):
        exposure = np.clip(multiplier * (wealth - floor), 0, wealth)
        wealth = wealth + exposure * r[:, t]
    return bh, cm, wealth


rows = {}
for label, rho in {"trending (rho = 0.3)": 0.3, "mean-reverting (rho = -0.3)": -0.3}.items():
    bh, cm, cppi = run_rules(simulate_paths(10_000, 60, rng, rho, mu=0.0))
    rows[label] = {"buy-and-hold mean": bh.mean(), "constant mix mean": cm.mean(), "CPPI mean": cppi.mean(),
                   "CPPI 1st percentile": np.percentile(cppi, 1), "constant mix 1st percentile": np.percentile(cm, 1)}
pd.DataFrame(rows).T

# %%
r = simulate_paths(4000, 60, rng, 0.0)
bh, cm, cppi = run_rules(r)
stock = np.prod(1 + r, axis=1)
order = np.argsort(stock)
plt.plot(stock[order], bh[order], label="buy-and-hold (linear)")
plt.plot(stock[order], cm[order], ".", ms=2, alpha=0.4, label="constant mix (concave)")
plt.plot(stock[order], cppi[order], ".", ms=2, alpha=0.4, label="CPPI (convex)")
plt.xlabel("terminal value of the stock index")
plt.ylabel("terminal wealth")
plt.title("Payoff profiles of dynamic strategies (Perold and Sharpe, 1988)")
plt.legend()
plt.show()

# %% [markdown]
# Constant mix beats buy-and-hold when returns mean-revert and lags when they trend; CPPI does the opposite and protects its floor. The payoff diagram shows the concave and convex shapes.
#
# ## 5. Brinson attribution

# %%
def brinson(wb, rb, wp, rp):
    Rb = wb @ rb
    return pd.DataFrame({
        "allocation": (wp - wb) * (rb - Rb),
        "selection": wb * (rp - rb),
        "interaction": (wp - wb) * (rp - rb),
    })


attr = brinson(np.array([0.6, 0.4]), np.array([0.10, 0.03]), np.array([0.7, 0.3]), np.array([0.09, 0.04]))
attr.index = ["equities", "bonds"]
attr.loc["total"] = attr.sum()
attr

# %% [markdown]
# The totals reproduce Problem Set 12, Question 4: allocation +0.70%, selection -0.20%, interaction -0.20%, for an active return of +0.30%.
#
# ## 6. Combining the strategy families of the course
#
# Finally we simulate monthly returns of seven strategy families with stylised properties drawn from earlier weeks: an equity market factor, a value-momentum factor blend, trend-following (convex in equity crashes), relative value and merger arbitrage (concave), FX carry (crash-prone), credit and put writing (concave). We then compare an equal-capital portfolio with a risk-budgeted portfolio that equalises volatility contributions. The risk-budgeted portfolio uses no estimates of expected returns, so it implicitly treats the families as having similar Sharpe ratios, in line with the advice in the notes to shrink historical Sharpe ratios towards a common value.

# %%
def simulate_families(n_months, rng):
    m = rng.standard_t(4, n_months) * 0.04 * np.sqrt(2 / 4) + 0.005
    crash = np.minimum(m + 0.05, 0.0)                      # negative part of large equity falls
    fam = {
        "equity market": m,
        "value + momentum": 0.003 + rng.normal(0, 0.02, n_months),
        "trend-following": 0.004 - 1.2 * crash + 0.3 * np.abs(m) - 0.01 + rng.normal(0, 0.025, n_months),
        "relative value / merger arb": 0.004 + 0.4 * crash + rng.normal(0, 0.008, n_months),
        "FX carry": 0.003 + 0.6 * crash + rng.normal(0, 0.018, n_months),
        "credit": 0.002 + 0.15 * m + 0.25 * crash + rng.normal(0, 0.008, n_months),
        "put writing": 0.004 + 0.35 * np.minimum(m, 0) + 0.1 * np.maximum(m, 0) + rng.normal(0, 0.006, n_months),
    }
    return pd.DataFrame(fam)


fam = simulate_families(600, rng)
desc = pd.DataFrame({
    "Sharpe": np.sqrt(12) * fam.mean() / fam.std(),
    "vol (annual)": np.sqrt(12) * fam.std(),
    "skewness": fam.skew(),
    "corr with equity": fam.corrwith(fam["equity market"]),
    "mean in worst 5% equity months": fam[fam["equity market"] <= fam["equity market"].quantile(0.05)].mean(),
})
desc

# %%
cov = np.cov(fam.values, rowvar=False)
w_equal = np.full(fam.shape[1], 1 / fam.shape[1])
w_erc = equal_risk_contribution(cov)


def portfolio_summary(w, data):
    r = data.values @ w
    r = pd.Series(r)
    wealth = (1 + r).cumprod()
    worst = data["equity market"] <= data["equity market"].quantile(0.05)
    return {"Sharpe": np.sqrt(12) * r.mean() / r.std(), "vol (annual)": np.sqrt(12) * r.std(),
            "skewness": r.skew(), "max drawdown": (wealth / wealth.cummax() - 1).min(),
            "mean in worst 5% equity months": r[worst.values].mean()}


pd.DataFrame({"equal capital": portfolio_summary(w_equal, fam),
              "equal risk contribution": portfolio_summary(w_erc, fam)}).T

# %%
pd.DataFrame({"equal capital": w_equal, "equal risk contribution": w_erc}, index=fam.columns).plot.barh()
plt.title("Weights of the combined portfolios")
plt.show()

# %% [markdown]
# Equal capital weights let the most volatile families, the equity market and trend-following, dominate risk. Equalising risk contributions gives more capital to the low-volatility families, which are concave, and less to equities, while trend-following continues to offset part of their crash exposure. The combination has a higher Sharpe ratio than any single family, but its tail behaviour depends on the balance between convex and concave strategies, which is the central design choice in allocating across the strategy families of this course.
#
# ## Exercises
#
# 1. In Section 1, shrink the means towards the equilibrium returns of Section 2 instead of the grand mean. How does the true Sharpe ratio change?
# 2. In Section 3, raise the correlation between government bonds and equities to 0.5 and recompute risk parity. What happens to its advantage over 60/40?
# 3. In Section 6, remove trend-following from the set of families and recompute both portfolios. How do the skewness and the mean return in the worst equity months change?
