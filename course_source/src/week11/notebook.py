# %% [markdown]
# # Week 11 worked examples: income and yield strategies
#
# *Investment Strategies: Theory, Evidence and Implementation*
#
# The notebook (1) simulates an equity index with stochastic volatility, crashes and a variance risk premium in option prices, (2) compares buy-and-hold, covered call and put-writing strategies in the spirit of Whaley (2002), and verifies put-call parity numerically, (3) runs a short variance swap programme as studied by Carr and Wu (2009), and (4) simulates a credit portfolio in which defaults and spread widening cluster in recessions, to compare the spread with expected losses as in Elton, Gruber, Agrawal and Mann (2001).

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

rng = np.random.default_rng(seed=11)
plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# %% [markdown]
# ## 1. An index with a variance risk premium
#
# Monthly log returns have stochastic volatility $\sigma_t$ (a log-AR(1) process around 16%) and, with probability 1.5% per month, a crash of about $-15\%$ that also raises volatility. Options are priced with the Black-Scholes formula at an implied volatility equal to the conditional expected volatility times 1.08 plus 1.5 volatility points, so implied volatility exceeds realised volatility on average.

# %%
def bs_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - sigma * np.sqrt(T))


def bs_put(S, K, T, r, sigma):
    return bs_call(S, K, T, r, sigma) - S + K * np.exp(-r * T)


def simulate_index(n_months, rng, mu=0.007, base_vol=0.16, crash_prob=0.015, crash_size=-0.15):
    log_v = 0.0
    rets, vols, implied = np.empty(n_months), np.empty(n_months), np.empty(n_months)
    for t in range(n_months):
        sigma = base_vol * np.exp(log_v)
        implied[t] = 1.08 * sigma + 0.015
        crash = rng.random() < crash_prob
        r = mu - 0.5 * sigma**2 / 12 + sigma / np.sqrt(12) * rng.standard_normal()
        if crash:
            r += crash_size + rng.normal(0, 0.03)
        rets[t], vols[t] = np.expm1(r), sigma
        log_v = 0.85 * log_v + rng.normal(0, 0.12) + (0.6 if crash else 0.0)
    return rets, vols, implied


R, true_vol, impl_vol = simulate_index(600, rng)
print(f"average implied vol {impl_vol.mean():.3f}, realised vol of monthly returns {np.sqrt(12) * R.std():.3f}")

# %% [markdown]
# ## 2. Buy-and-hold, covered calls and put writing
#
# Each month the covered call holds the index and sells a one-month call at the money; the put writer holds cash and sells a one-month put at the money. The risk-free rate is 2%. By put-call parity the two option strategies should have nearly identical returns.

# %%
def option_strategies(R, implied, r=0.02, moneyness=1.0):
    T = 1 / 12
    S0, K = 1.0, moneyness
    call = bs_call(S0, K, T, r, implied)
    put = bs_put(S0, K, T, r, implied)
    ST = 1 + R
    covered = (ST - np.maximum(ST - K, 0) + call * np.exp(r * T)) / S0 - 1
    cash = K * np.exp(-r * T)
    putwrite = (cash * np.exp(r * T) - np.maximum(K - ST, 0) + put * np.exp(r * T)) / cash - 1
    return covered, putwrite, call, put


def stats(x, rf=0.02):
    x = pd.Series(x)
    ex = x - rf / 12
    wealth = (1 + x).cumprod()
    return {"mean (annual)": 12 * x.mean(), "vol (annual)": np.sqrt(12) * x.std(),
            "Sharpe": np.sqrt(12) * ex.mean() / x.std(), "skewness": x.skew(),
            "worst month": x.min(), "max drawdown": (wealth / wealth.cummax() - 1).min()}


covered, putwrite, call_prem, put_prem = option_strategies(R, impl_vol)
pd.DataFrame({"index": stats(R), "covered call (ATM)": stats(covered), "put write (ATM)": stats(putwrite)}).T

# %%
print(f"correlation covered call vs put write: {np.corrcoef(covered, putwrite)[0, 1]:.4f}")
fig, ax = plt.subplots()
ax.scatter(R, covered, s=6, alpha=0.5, label="covered call")
ax.scatter(R, R, s=2, alpha=0.3, label="index")
ax.set_xlabel("index monthly return")
ax.set_ylabel("strategy monthly return")
ax.set_title("A covered call gives up the upside and keeps the downside")
ax.legend()
plt.show()

# %% [markdown]
# The option strategies have lower volatility than the index and, because options are priced above their fair value on average, a higher Sharpe ratio. Their skewness is strongly negative and their worst months are almost as bad as the index's: the volatility reduction comes from capping the upside. The covered call and the put write are almost perfectly correlated, as put-call parity requires; small differences arise only from how the cash and the premium are invested.
#
# ## 3. A short variance swap programme
#
# Each month the fund sells a one-month variance swap with strike equal to the squared implied volatility and vega notional of 1, so the payoff per month is $(\sigma_{\text{impl}}^2 - \sigma_{\text{real}}^2)/(2\sigma_{\text{impl}})$ in volatility units. We approximate the realised variance of the month by $12 R_t^2$ plus the true diffusive variance, which captures the effect of crashes.

# %%
def short_variance_pnl(R, implied, true_vol):
    realised_var = 0.5 * (12 * R**2) + 0.5 * true_vol**2
    return (implied**2 - realised_var) / (2 * implied)


vs = short_variance_pnl(R, impl_vol, true_vol)
print(f"share of profitable months: {np.mean(vs > 0):.2f}")
print(f"average monthly P&L: {vs.mean():.4f}, worst month: {vs.min():.4f}, best month: {vs.max():.4f}")
print(f"months of average P&L needed to recover the worst month: {-vs.min() / vs.mean():.0f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].hist(vs, bins=80)
axes[0].set_title("Monthly P&L of a short variance swap")
axes[1].plot(np.cumsum(vs))
axes[1].set_title("Cumulative P&L")
plt.tight_layout()
plt.show()

# %% [markdown]
# Most months are profitable, but the left tail is long: one crash month erases many months of premium, as in Problem Set 11.
#
# ## 4. Credit returns when defaults cluster
#
# A portfolio of 200 BBB bonds with five-year duration is held for 40 years. The economy switches between expansion and recession (a two-state Markov chain). The annual default probability is 0.2% in expansions and 2.0% in recessions, the recovery rate is 40% in expansions and 30% in recessions, and the spread is 150 bp in expansions and widens to 350 bp in recessions. Monthly excess return over government bonds equals spread income minus default losses minus duration times the change in spread.

# %%
def simulate_credit(n_months, rng, p_enter_rec=0.015, p_exit_rec=0.08, n_bonds=200, duration=5.0):
    state = 0
    pd_annual = {0: 0.002, 1: 0.020}
    recovery = {0: 0.40, 1: 0.30}
    spread_level = {0: 0.015, 1: 0.035}
    spread = spread_level[0]
    out, states, losses = np.empty(n_months), np.empty(n_months, dtype=int), np.empty(n_months)
    for t in range(n_months):
        switch = rng.random() < (p_enter_rec if state == 0 else p_exit_rec)
        state = 1 - state if switch else state
        new_spread = 0.8 * spread + 0.2 * spread_level[state] + rng.normal(0, 0.001)
        defaults = rng.binomial(n_bonds, pd_annual[state] / 12)
        loss = defaults / n_bonds * (1 - recovery[state])
        out[t] = spread / 12 - loss - duration * (new_spread - spread)
        states[t], losses[t], spread = state, loss, new_spread
    return out, states, losses


credit, states, losses = simulate_credit(480, rng)
avg_spread = 0.015 * (states == 0).mean() + 0.035 * (states == 1).mean()
pd.Series({
    "share of months in recession": states.mean(),
    "average spread (approx.)": avg_spread,
    "average annual default loss": 12 * losses.mean(),
    "average annual excess return": 12 * credit.mean(),
    "excess return vol (annual)": np.sqrt(12) * credit.std(),
    "skewness": pd.Series(credit).skew(),
    "mean excess return in expansion (annual)": 12 * credit[states == 0].mean(),
    "mean excess return in recession (annual)": 12 * credit[states == 1].mean(),
})

# %%
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(np.cumprod(1 + credit), label="credit excess return index")
ymin, ymax = ax.get_ylim()
ax.fill_between(range(len(states)), ymin, ymax, where=states == 1, color="grey", alpha=0.3, label="recession")
ax.set_ylim(ymin, ymax)
ax.set_title("Credit returns are earned in expansions and lost in recessions")
ax.legend()
plt.show()

# %% [markdown]
# Average default losses are a small fraction of the average spread, so the credit investor earns a substantial excess return over the full sample. That return is earned in expansions and lost, with interest, in recessions, through defaults and spread widening. This is the systematic risk that Elton, Gruber, Agrawal and Mann (2001) find priced in corporate spreads.
#
# ## Exercises
#
# 1. Repeat Section 2 with calls struck 5% out of the money. How do the Sharpe ratio and the skewness of the covered call change?
# 2. Remove the variance risk premium (implied volatility equal to the true conditional volatility, plus a jump compensation of your choice). Are option-writing strategies still attractive?
# 3. In Section 4, double the recession default probability and find the spread in expansions at which the long-run excess return of credit falls to zero.
