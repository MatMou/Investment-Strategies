# %% [markdown]
# # Week 9 worked examples: event-driven strategies
#
# *Investment Strategies: Theory, Evidence and Implementation*
#
# The notebook (1) computes merger spreads and implied completion probabilities, (2) simulates a merger arbitrage portfolio whose deals fail more often in market downturns and estimates its piecewise-linear market exposure as in Mitchell and Pulvino (2001), (3) runs an event study on simulated takeover announcements following MacKinlay (1997), and (4) applies the Merton (1974) model to equity, default probabilities and credit spreads.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import norm

rng = np.random.default_rng(seed=9)
plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# %% [markdown]
# ## 1. Spreads and implied probabilities

# %%
def cash_deal_metrics(price, offer, fallback, months, rf=0.0):
    """Spread, annualised return and implied completion probability of a cash deal."""
    tau = months / 12
    spread = offer / price - 1
    implied = (price * (1 + rf) ** tau - fallback) / (offer - fallback)
    return {"spread": spread, "annualised": (1 + spread) ** (1 / tau) - 1, "implied probability": implied}


def expected_return(price, offer, fallback, prob):
    return (prob * offer + (1 - prob) * fallback) / price - 1


print(pd.Series(cash_deal_metrics(46, 50, 36, 6, rf=0.04)))

probs = np.linspace(0.5, 1.0, 51)
plt.plot(probs, [expected_return(46, 50, 36, p) for p in probs])
plt.axhline(0, color="k", lw=0.5)
plt.axvline(cash_deal_metrics(46, 50, 36, 6)["implied probability"], ls=":", color="grey", label="implied (no discounting)")
plt.xlabel("true probability of completion")
plt.ylabel("expected 6-month return")
plt.title("Merger arbitrage: the edge lies in the probability estimate")
plt.legend()
plt.show()

# %% [markdown]
# Each percentage point of completion probability is worth 14/46, about 0.3 percentage points of return here, because the downside on failure (46 to 36) is much larger than the upside on completion (46 to 50).
#
# ## 2. A merger arbitrage portfolio with state-dependent failure
#
# We simulate 40 years of monthly market returns. The portfolio holds 30 deals at any time. Each month every deal is resolved with probability 1/5: it completes and earns its remaining spread, or it fails and loses 30%. The probability of failure is 6% in normal months and rises sharply when the market falls by more than 4% in a month, because acquirers walk away and financing disappears. Unresolved deals earn a monthly accrual of the spread. New deals replace resolved ones.

# %%
def simulate_merger_portfolio(market, rng, n_deals=30, resolve_prob=0.2, spread=0.06,
                              base_fail=0.06, crash_sensitivity=10.0, fail_loss=0.30):
    """Monthly returns of an equal-weighted merger arbitrage portfolio."""
    out = np.empty(len(market))
    for t, m in enumerate(market):
        p_fail = np.clip(base_fail + crash_sensitivity * max(-m - 0.04, 0.0), 0, 0.9)
        resolved = rng.random(n_deals) < resolve_prob
        failed = resolved & (rng.random(n_deals) < p_fail)
        completed = resolved & ~failed
        accrual = spread * resolve_prob          # expected monthly accrual while pending
        r = np.where(failed, -fail_loss, np.where(completed, accrual, accrual * 0.5))
        out[t] = r.mean() + 0.10 * m + rng.normal(0, 0.008)
    return out


market = rng.standard_t(5, 480) * 0.035 + 0.006
merger = simulate_merger_portfolio(market, rng)


def piecewise_regression(y, x, threshold):
    """Mitchell-Pulvino style regression with separate slopes below and above a threshold."""
    down = np.minimum(x - threshold, 0.0)
    X = sm.add_constant(np.column_stack([x, down]))
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return {"alpha (annual)": 12 * fit.params[0], "beta above threshold": fit.params[1],
            "beta below threshold": fit.params[1] + fit.params[2], "t (extra downside beta)": fit.tvalues[2]}


linear = sm.OLS(merger, sm.add_constant(market)).fit()
summary = pd.Series({"mean (annual)": 12 * merger.mean(), "vol (annual)": np.sqrt(12) * merger.std(),
                     "Sharpe": np.sqrt(12) * merger.mean() / merger.std(),
                     "skewness": pd.Series(merger).skew(), "linear beta": linear.params[1]})
pd.concat([summary, pd.Series(piecewise_regression(merger, market, -0.04))])

# %%
grid = np.linspace(market.min(), market.max(), 100)
pw = piecewise_regression(merger, market, -0.04)
fit_line = np.where(grid >= -0.04,
                    pw["alpha (annual)"] / 12 + pw["beta above threshold"] * grid,
                    pw["alpha (annual)"] / 12 + pw["beta above threshold"] * -0.04 + pw["beta below threshold"] * (grid + 0.04))
plt.scatter(market, merger, s=8, alpha=0.5)
plt.plot(grid, fit_line, "r")
plt.xlabel("market return")
plt.ylabel("merger arbitrage return")
plt.title("Merger arbitrage resembles a short put on the market")
plt.show()

# %% [markdown]
# The linear beta is small and the Sharpe ratio attractive, but the piecewise regression reveals a much larger exposure in down markets. A linear factor model would attribute too much of the return to alpha; the correct benchmark includes an option-like factor, as Agarwal and Naik (2004) propose.
#
# ## 3. An event study of takeover announcements
#
# We simulate 200 targets. Daily returns follow a market model; the announcement adds an abnormal return of about 25% on day 0, with some leakage over the preceding five days. We estimate the market model on days $-250$ to $-21$ and compute abnormal returns for days $-20$ to $+20$.

# %%
def simulate_event_returns(n_events, rng, est=(-250, -21), win=(-20, 20), premium=0.25, leak=0.04):
    days = np.arange(est[0], win[1] + 1)
    mkt = rng.normal(0.0004, 0.01, (n_events, days.size))
    beta = rng.normal(1.0, 0.3, n_events)[:, None]
    eps = rng.normal(0, 0.02, (n_events, days.size))
    ret = 0.0002 + beta * mkt + eps
    jump = rng.normal(premium, 0.08, n_events)
    ret[:, days == 0] += jump[:, None]
    pre = (days >= -5) & (days < 0)
    ret[:, pre] += (leak / pre.sum()) * rng.lognormal(0, 0.5, (n_events, 1))
    return days, ret, mkt


def event_study(days, ret, mkt, est=(-250, -21), win=(-20, 20)):
    """Market-model abnormal returns, average CAR and its standard error."""
    e_mask = (days >= est[0]) & (days <= est[1])
    w_mask = (days >= win[0]) & (days <= win[1])
    ars, sigmas = [], []
    for i in range(ret.shape[0]):
        fit = sm.OLS(ret[i, e_mask], sm.add_constant(mkt[i, e_mask])).fit()
        ar = ret[i, w_mask] - (fit.params[0] + fit.params[1] * mkt[i, w_mask])
        ars.append(ar)
        sigmas.append(np.std(fit.resid, ddof=2))
    ars, sigmas = np.array(ars), np.array(sigmas)
    car = np.cumsum(ars, axis=1)
    k = np.arange(1, w_mask.sum() + 1)
    se_avg_car = np.sqrt(np.mean(sigmas**2) * k / ret.shape[0])
    return days[w_mask], ars, car, se_avg_car


days, ret, mkt = simulate_event_returns(200, rng)
wdays, ars, car, se = event_study(days, ret, mkt)
avg_car = car.mean(axis=0)

plt.plot(wdays, avg_car, label="average CAR")
plt.fill_between(wdays, avg_car - 1.96 * se, avg_car + 1.96 * se, alpha=0.3, label="95% band under H0")
plt.axvline(0, color="k", lw=0.5)
plt.xlabel("event day")
plt.title("Cumulative abnormal returns around takeover announcements")
plt.legend()
plt.show()

idx0 = np.where(wdays == 0)[0][0]
pd.Series({"average AR day 0": ars[:, idx0].mean(),
           "t-stat AR day 0": ars[:, idx0].mean() / (se[0]),
           "average CAR(-5,-1)": ars[:, idx0 - 5: idx0].sum(axis=1).mean(),
           "average CAR(-20,+20)": avg_car[-1],
           "t-stat CAR(-20,+20)": avg_car[-1] / se[-1]})

# %% [markdown]
# The announcement return is overwhelmingly significant, and the pre-announcement run-up is also detected, which in real data would prompt questions about leakage. After day 0 the average CAR is flat: in this simulation there is no post-announcement drift, which is what market efficiency predicts for the target's price once the offer is public.
#
# ## 4. The Merton model
#
# We compute equity value, the risk-neutral default probability and the credit spread for a firm with assets of 100 and asset volatility of 25%, as the face value of one-year debt rises.

# %%
def merton(V, D, T, r, sigma):
    d1 = (np.log(V / D) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    equity = V * norm.cdf(d1) - D * np.exp(-r * T) * norm.cdf(d2)
    debt = V - equity
    spread = -np.log(debt / D) / T - r
    equity_vol = V / equity * norm.cdf(d1) * sigma
    return {"equity": equity, "debt": debt, "PD (risk-neutral)": norm.cdf(-d2),
            "credit spread": spread, "equity volatility": equity_vol}


table = pd.DataFrame({D: merton(100, D, 1.0, 0.03, 0.25) for D in (40, 60, 80, 90, 100, 110)}).T
table.index.name = "face value of debt"
table

# %%
Ts = np.linspace(0.25, 10, 60)
for D in (50, 80, 110):
    plt.plot(Ts, [1e4 * merton(100, D, T, 0.03, 0.25)["credit spread"] for T in Ts], label=f"face value {D}")
plt.xlabel("maturity (years)")
plt.ylabel("credit spread (bp)")
plt.title("Merton model term structures of credit spreads")
plt.legend()
plt.show()

# %% [markdown]
# Low-leverage firms have upward-sloping spread curves, because default becomes possible only over longer horizons. Highly levered firms, already close to default, have downward-sloping curves: if they survive the near term, their prospects improve. Equity volatility rises steeply with leverage, which is why distressed equity behaves like a deep option. The case $D = 80$ reproduces Problem Set 9, Question 4.
#
# ## Exercises
#
# 1. In Section 2, set the crash sensitivity to zero. How do the Sharpe ratio, skewness and downside beta change? What does this say about where merger arbitrage returns come from?
# 2. Add post-announcement drift of 2% over days 1 to 20 to the event simulation and check whether the event study detects it.
# 3. Use the Merton model to back out the asset value and asset volatility from an observed equity value of 20 and equity volatility of 70%, with debt of face value 90 maturing in one year.
