# %% [markdown]
# # Week 7 worked examples: pairs trading and statistical arbitrage
#
# *Investment Strategies: Theory, Evidence and Implementation*
#
# The notebook (1) simulates a cointegrated and a spuriously correlated pair and applies the Engle and Granger (1987) test, (2) estimates Ornstein-Uhlenbeck parameters and the half-life of the spread, (3) backtests a threshold strategy out of sample with transaction costs, (4) implements the distance method of Gatev, Goetzmann and Rouwenhorst (2006) on a simulated universe, and (5) shows how occasional breakdowns of the relation generate negatively skewed returns.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint

rng = np.random.default_rng(seed=17)
warnings.filterwarnings("ignore", category=FutureWarning)
plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# %% [markdown]
# ## 1. Cointegrated and merely correlated pairs
#
# Pair 1 is cointegrated: $x_t$ is a random walk in log prices and $y_t = c + \gamma x_t + s_t$, where the spread $s_t$ is an Ornstein-Uhlenbeck process. Pair 2 consists of two random walks whose daily returns are highly correlated, so their prices look similar over short windows but drift apart without bound.

# %%
def simulate_ou(n, kappa, theta, sigma, rng, s0=None, dt=1.0):
    """Exact discretisation of an Ornstein-Uhlenbeck process."""
    b = np.exp(-kappa * dt)
    sd = sigma * np.sqrt((1 - b**2) / (2 * kappa))
    s = np.empty(n)
    s[0] = theta if s0 is None else s0
    for t in range(1, n):
        s[t] = theta + b * (s[t - 1] - theta) + sd * rng.standard_normal()
    return s


def random_walk(n, vol, rng, drift=0.0, start=0.0):
    return start + np.cumsum(drift + vol * rng.standard_normal(n))


n_days = 1250
x1 = random_walk(n_days, 0.015, rng, start=np.log(40))
spread = simulate_ou(n_days, kappa=0.05, theta=0.0, sigma=0.012, rng=rng)
y1 = 0.2 + 1.25 * x1 + spread

shocks = rng.multivariate_normal([0, 0], [[0.015**2, 0.9 * 0.015**2], [0.9 * 0.015**2, 0.015**2]], n_days)
x2 = np.log(40) + np.cumsum(shocks[:, 0])
y2 = np.log(40) + np.cumsum(shocks[:, 1])

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(np.exp(y1), label="Y"); axes[0].plot(np.exp(x1), label="X"); axes[0].set_title("Pair 1: cointegrated")
axes[1].plot(np.exp(y2), label="Y"); axes[1].plot(np.exp(x2), label="X"); axes[1].set_title("Pair 2: correlated random walks")
for ax in axes:
    ax.legend()
plt.tight_layout()
plt.show()

# %%
def engle_granger(y, x):
    """Two-step Engle-Granger: OLS hedge ratio, then ADF on residuals (EG p-value from statsmodels)."""
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    resid = fit.resid
    adf_stat = adfuller(resid, maxlag=1, regression="c", autolag=None)[0]
    eg_stat, eg_p, eg_crit = coint(y, x, trend="c", maxlag=1, autolag=None)
    return {"hedge ratio": fit.params[1], "ADF stat on residuals": adf_stat,
            "EG p-value": eg_p, "EG 5% critical": eg_crit[1],
            "return correlation": np.corrcoef(np.diff(y), np.diff(x))[0, 1]}


pd.DataFrame({"pair 1": engle_granger(y1, x1), "pair 2": engle_granger(y2, x2)})

# %% [markdown]
# Pair 2 has a higher daily return correlation than pair 1, yet only pair 1 is cointegrated. Correlation of returns measures short-run co-movement; cointegration measures whether prices are tied together in the long run, which is what a convergence trade needs.
#
# ## 2. Ornstein-Uhlenbeck parameters and half-life
#
# Regressing the spread on its lagged value gives $s_{t+1} = a + b s_t + e$, from which $\theta = a/(1-b)$, $\kappa = -\ln b$ and the half-life $\ln 2/\kappa$ follow.

# %%
def fit_ou(s, dt=1.0):
    """Estimate OU parameters from an AR(1) regression."""
    fit = sm.OLS(s[1:], sm.add_constant(s[:-1])).fit()
    a, b = fit.params
    resid_sd = np.std(fit.resid, ddof=2)
    kappa = -np.log(b) / dt
    return {"a": a, "b": b, "theta": a / (1 - b), "kappa": kappa,
            "half-life": np.log(2) / kappa, "stationary sd": resid_sd / np.sqrt(1 - b**2)}


hedge = sm.OLS(y1, sm.add_constant(x1)).fit().params
est_spread = y1 - hedge[0] - hedge[1] * x1
ou = fit_ou(est_spread)
truth = {"kappa": 0.05, "half-life": np.log(2) / 0.05, "stationary sd": 0.012 / np.sqrt(0.1)}
pd.DataFrame({"estimate": pd.Series(ou), "true": pd.Series(truth)})

# %% [markdown]
# ## 3. An out-of-sample threshold strategy
#
# We estimate the hedge ratio and OU parameters on the first 500 days and trade the remaining 750 days. The position is short the spread when $z > 2$, long when $z < -2$, and closed when $z$ crosses zero. Each change of position costs 10 basis points per leg.

# %%
def threshold_positions(z, entry=2.0, exit=0.0):
    """Position in the spread (+1 long, -1 short, 0 flat) from a z-score path."""
    pos = np.zeros(len(z))
    for t in range(1, len(z)):
        prev = pos[t - 1]
        if prev == 0:
            pos[t] = -1 if z[t] > entry else (1 if z[t] < -entry else 0)
        elif prev == -1:
            pos[t] = 0 if z[t] <= exit else -1
        else:
            pos[t] = 0 if z[t] >= -exit else 1
    return pos


def backtest_spread(s, pos, cost_per_leg=0.001, legs=2):
    """Daily P&L of holding pos (decided at t) in the spread over t to t+1, net of costs."""
    pnl = pos[:-1] * np.diff(s)
    trades = np.abs(np.diff(np.r_[0, pos[:-1]]))
    return pnl - trades * cost_per_leg * legs


split = 500
h = sm.OLS(y1[:split], sm.add_constant(x1[:split])).fit().params
s_all = y1 - h[0] - h[1] * x1
par = fit_ou(s_all[:split])
z = (s_all - par["theta"]) / par["stationary sd"]
pos = threshold_positions(z[split:])
pnl = backtest_spread(s_all[split:], pos)

print(f"round trips: {int(np.sum(np.abs(np.diff(np.r_[0, pos])) > 0) / 2)}")
print(f"total log P&L per unit spread: {pnl.sum():.4f}, gross {np.sum(pos[:-1] * np.diff(s_all[split:])):.4f}")

fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
axes[0].plot(z[split:]); axes[0].axhline(2, ls=":", c="r"); axes[0].axhline(-2, ls=":", c="r"); axes[0].axhline(0, c="k", lw=0.5)
axes[0].set_title("Out-of-sample z-score and position")
axes[0].plot(pos, c="orange", alpha=0.7)
axes[1].plot(np.cumsum(pnl)); axes[1].set_title("Cumulative P&L net of costs")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. The distance method on a simulated universe
#
# The universe has 40 stocks. Ten of them form five genuinely cointegrated pairs; the remaining 30 load on a common market factor and an industry factor, which makes many of them look similar. In a 250-day formation period we normalise prices, compute the sum of squared distances for all 780 pairs, select the five closest, and trade them in the next 125 days with the two-standard-deviation rule.

# %%
def simulate_universe(n_days, rng, n_true_pairs=5, n_other=30):
    mkt = np.cumsum(0.01 * rng.standard_normal(n_days))
    ind = np.cumsum(0.008 * rng.standard_normal((n_days, 3)), axis=0)
    prices, truth = [], []
    for k in range(n_true_pairs):
        base = mkt + np.cumsum(0.012 * rng.standard_normal(n_days))
        sp = simulate_ou(n_days, 0.06, 0.0, 0.012, rng)
        prices += [base + sp / 2, base - sp / 2]
        truth.append((2 * k, 2 * k + 1))
    for j in range(n_other):
        prices.append(mkt + ind[:, j % 3] + np.cumsum(0.009 * rng.standard_normal(n_days)))
    return np.exp(np.column_stack(prices)), truth


def select_pairs(prices, n_pairs):
    norm = prices / prices[0]
    n = norm.shape[1]
    ssd = [(np.sum((norm[:, i] - norm[:, j]) ** 2), i, j) for i in range(n) for j in range(i + 1, n)]
    return sorted(ssd)[:n_pairs]


def trade_pair(form, trade, i, j, entry=2.0):
    """Gatev et al. style trading: open at 2 formation sds, close when prices cross."""
    sd = np.std(form[:, i] / form[0, i] - form[:, j] / form[0, j])
    pi, pj = trade[:, i] / trade[0, i], trade[:, j] / trade[0, j]
    ret_i, ret_j = trade[1:, i] / trade[:-1, i] - 1, trade[1:, j] / trade[:-1, j] - 1
    pos, pnl = 0, []
    for t in range(len(pi) - 1):
        d = pi[t] - pj[t]
        if pos == 0 and abs(d) > entry * sd:
            pos = -np.sign(d)                    # +1: long i short j
        elif pos != 0 and np.sign(d) == pos:     # prices have crossed
            pos = 0
        pnl.append(pos * (ret_i[t] - ret_j[t]))
    return np.array(pnl)


prices, truth = simulate_universe(375, rng)
form, trade = prices[:250], prices[250:]
chosen = select_pairs(form, 5)
rows = []
for d, i, j in chosen:
    pnl = trade_pair(form, trade, i, j)
    rows.append({"pair": (i, j), "true pair": (i, j) in truth, "SSD": d, "trading return": pnl.sum()})
selection = pd.DataFrame(rows)
print(f"true pairs among the five selected: {selection['true pair'].sum()}")
selection

# %% [markdown]
# The distance method picks a mixture of true pairs and stocks that merely moved together during the formation period because they share the market and industry factors. The false pairs have no reason to converge, so their trading returns are noise at best. A cointegration filter, applied after the distance screen, can reduce the share of false pairs (Exercise 2).
#
# ## 5. Breakdown risk and negative skewness
#
# We simulate 5,000 independent trades. Each trade opens at $z = 2$ and is closed at $z = 0$ or after 60 days. With probability 10% the relation breaks at the start of the trade, and the spread becomes a random walk with the same volatility.

# %%
def simulate_trade(rng, kappa=0.05, sigma=0.012, p_break=0.10, max_days=60, cost=0.002):
    sd = sigma / np.sqrt(2 * kappa)
    s0 = 2 * sd
    broken = rng.random() < p_break
    if broken:
        path = s0 + np.cumsum(sd * np.sqrt(2 * kappa) * rng.standard_normal(max_days))
    else:
        path = simulate_ou(max_days + 1, kappa, 0.0, sigma, rng, s0=s0)[1:]
    hit = np.where(path <= 0)[0]
    end = path[hit[0]] if hit.size else path[-1]
    return (s0 - end) - cost, broken


trades = np.array([simulate_trade(rng) for _ in range(5000)])
pnl, broken = trades[:, 0], trades[:, 1].astype(bool)
print(f"mean P&L {pnl.mean():.4f}, share of winning trades {np.mean(pnl > 0):.2f}, skewness {pd.Series(pnl).skew():.2f}")
print(f"mean P&L of broken trades {pnl[broken].mean():.4f}, of intact trades {pnl[~broken].mean():.4f}")

plt.hist(pnl[~broken], bins=60, alpha=0.6, label="relation intact")
plt.hist(pnl[broken], bins=60, alpha=0.6, label="relation broken")
plt.title("Distribution of trade P&L")
plt.xlabel("P&L per unit spread")
plt.legend()
plt.show()

# %% [markdown]
# Most trades win a small amount, while broken relations produce a long left tail. The strategy's Sharpe ratio in a period without breaks would greatly understate its risk.
#
# ## Exercises
#
# 1. In Section 3, vary the entry threshold from 1 to 3 and plot net P&L against the threshold. Where is the optimum, and how does it depend on the cost assumption?
# 2. In Section 4, add an Engle-Granger filter (EG p-value below 5% in the formation period) after the distance screen. How many false pairs are removed, and how many true pairs are lost?
# 3. In Section 5, add a stop-loss at $z = 4$. How do the mean, skewness and share of winning trades change?
