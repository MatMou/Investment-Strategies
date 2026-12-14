# %% [markdown]
# # Week 10 worked examples: global macro, carry, rates and currencies
#
# *Investment Strategies: Theory, Evidence and Implementation*
#
# The notebook (1) simulates a cross-section of currencies whose returns contain a forward premium bias and crash risk linked to a global volatility factor, (2) runs the Fama (1984) regression, (3) builds the dollar and carry factors of Lustig, Roussanov and Verdelhan (2011) and studies the skewness and volatility exposure of carry, (4) computes bond carry and roll-down along a yield curve as in Koijen, Moskowitz, Pedersen and Vrugt (2018), and (5) evaluates a Taylor (1993) rule.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

rng = np.random.default_rng(seed=12)
plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# %% [markdown]
# ## 1. Simulating currencies with carry and crash risk
#
# For each of 12 currencies, the annual interest differential against the US dollar, $d_{it} = i^*_{it} - i_t$, follows a persistent AR(1) around a currency-specific mean between $-2\%$ and $+6\%$. The log spot rate $s_{it}$ (dollars per unit of foreign currency) changes by
# $$\Delta s_{i,t+1} = -\tfrac{1}{12}\, b_{\text{UIP}}\, d_{it} - \kappa\, d_{it}\, J_{t+1} + \sigma_i e_{i,t+1} + \sigma_g g_{t+1},$$
# where $b_{\text{UIP}} = 0.2$ captures partial depreciation of high-interest currencies, $J_{t+1}$ is a positively skewed global volatility shock (mostly small, occasionally large) and $g$ a common dollar shock. High-interest currencies depreciate when global volatility jumps. The excess return of a long forward position is $rx_{i,t+1} = d_{it}/12 + \Delta s_{i,t+1}$.

# %%
def simulate_currencies(n_ccy, n_months, rng, b_uip=0.2, kappa=0.6, crash_prob=0.03):
    mean_diff = np.linspace(-0.02, 0.06, n_ccy)
    d = mean_diff.copy()
    vol = rng.uniform(0.05, 0.09, n_ccy) / np.sqrt(12)
    diffs, rx, ds, J = (np.empty((n_months, n_ccy)), np.empty((n_months, n_ccy)),
                        np.empty((n_months, n_ccy)), np.empty(n_months))
    for t in range(n_months):
        jump = rng.random() < crash_prob
        J[t] = rng.normal(0.0, 0.3) + (rng.exponential(4.0) if jump else 0.0)   # "VIX shock" in std units
        g = rng.normal(0, 0.02)
        ds[t] = -b_uip * d / 12 - kappa * d * J[t] / 12 * 4 + vol * rng.standard_normal(n_ccy) + g
        diffs[t] = d
        rx[t] = d / 12 + ds[t]
        d = mean_diff + 0.97 * (d - mean_diff) + rng.normal(0, 0.003, n_ccy)
    return diffs, ds, rx, J


diffs, ds, rx, vix_shock = simulate_currencies(12, 480, rng)
pd.DataFrame({"mean interest differential": diffs.mean(axis=0), "mean spot change (annual)": 12 * ds.mean(axis=0),
              "mean excess return (annual)": 12 * rx.mean(axis=0)}).round(4)

# %% [markdown]
# ## 2. The Fama regression
#
# By covered interest parity $f_t - s_t \approx -d_t/12$ per month. We pool all currencies and regress $\Delta s_{t+1}$ on $f_t - s_t$.

# %%
fwd_premium = (-diffs / 12).ravel()
spot_change = ds.ravel()
fama = sm.OLS(spot_change, sm.add_constant(fwd_premium)).fit(cov_type="cluster",
                                                            cov_kwds={"groups": np.repeat(np.arange(480), 12)})
print(f"b = {fama.params[1]:.2f} (s.e. {fama.bse[1]:.2f}); t-stat for b = 1: {(fama.params[1] - 1) / fama.bse[1]:.2f}")

# %% [markdown]
# The slope is far below one: high-interest currencies do not depreciate enough to offset their interest advantage. In the simulation the population slope is $b_{\text{UIP}} + 4\kappa\,\mathbb{E}[J] = 0.2 + 4 \times 0.6 \times 0.12 \approx 0.49$, smaller than one but positive. The estimate is noisy because spot changes are volatile relative to interest differentials, as in real data.
#
# ## 3. Dollar and carry factors
#
# Each month we sort currencies on their interest differential into three portfolios. The dollar factor is the average excess return of all currencies; the carry factor (HML$_{FX}$) is the top portfolio minus the bottom portfolio.

# %%
def carry_factors(diffs, rx, n_groups=3):
    T = rx.shape[0]
    dollar, carry, port = np.empty(T), np.empty(T), np.empty((T, n_groups))
    for t in range(T):
        groups = pd.qcut(diffs[t], n_groups, labels=False)
        port[t] = [rx[t, groups == g].mean() for g in range(n_groups)]
        dollar[t] = rx[t].mean()
        carry[t] = port[t, -1] - port[t, 0]
    return dollar, carry, port


def describe(x):
    x = pd.Series(x)
    return {"mean (annual)": 12 * x.mean(), "vol (annual)": np.sqrt(12) * x.std(),
            "Sharpe": np.sqrt(12) * x.mean() / x.std(), "skewness": x.skew(), "worst month": x.min()}


dollar, carry, port = carry_factors(diffs, rx)
pd.DataFrame({"low-carry portfolio": describe(port[:, 0]), "high-carry portfolio": describe(port[:, -1]),
              "dollar factor": describe(dollar), "carry factor": describe(carry)}).T

# %%
fit = sm.OLS(carry, sm.add_constant(vix_shock)).fit()
print(f"carry factor on volatility shock: slope {fit.params[1]:.4f} (t = {fit.tvalues[1]:.1f}), R2 = {fit.rsquared:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(np.cumprod(1 + carry))
axes[0].set_title("Cumulative carry factor")
axes[1].scatter(vix_shock, carry, s=8, alpha=0.5)
axes[1].set_xlabel("global volatility shock")
axes[1].set_ylabel("carry factor return")
axes[1].set_title("Carry loses when volatility jumps")
plt.tight_layout()
plt.show()

# %% [markdown]
# The carry factor earns a sizeable premium with a respectable Sharpe ratio, but its distribution is negatively skewed and its worst months coincide with volatility jumps. This is the pattern documented by Lustig, Roussanov and Verdelhan (2011) and Brunnermeier, Nagel and Pedersen (2009).
#
# A simple mitigation scales the carry position down after volatility shocks. We use the previous month's shock as a signal, so there is no look-ahead.

# %%
signal = np.r_[0.0, vix_shock[:-1]]
scaled = carry * np.where(signal > 1.0, 0.25, 1.0)
pd.DataFrame({"carry": describe(carry), "carry, scaled down after shocks": describe(scaled)}).T

# %% [markdown]
# Scaling after the first shock helps only to the extent that volatility shocks cluster; in this simulation they are independent from month to month, so the gain is small. Real volatility is persistent, which makes such rules more effective in practice, but crashes that arrive without warning remain unhedged (Exercise 2 asks you to make shocks persistent).
#
# ## 4. Bond carry and roll-down
#
# For an upward-sloping curve we compute, for each maturity, the one-year excess return if the curve stays unchanged: carry (yield minus the financing rate) plus roll-down ($D^{\text{mod}}_{n-1}(y_n - y_{n-1})$), and the parallel rise in yields that would offset it.

# %%
def par_curve(maturities, short=0.03, long=0.045, tau=3.0):
    return long + (short - long) * (1 - np.exp(-maturities / tau)) / (maturities / tau)


def modified_duration(y, m):
    return (1 - (1 + y) ** (-m)) / y


mats = np.arange(2, 31)
yields = par_curve(mats.astype(float))
fin = 0.03
rows = []
for n, y in zip(mats, yields):
    y_prev = par_curve(np.array([n - 1.0]))[0]
    dur = modified_duration(y_prev, n - 1)
    carry_n, roll = y - fin, dur * (y - y_prev)
    rows.append({"maturity": n, "yield": y, "carry": carry_n, "roll-down": roll,
                 "total": carry_n + roll, "break-even rise (bp)": 1e4 * (carry_n + roll) / dur})
bonds = pd.DataFrame(rows).set_index("maturity")
bonds.loc[[2, 5, 10, 20, 30]]

# %%
bonds[["carry", "roll-down", "total"]].plot()
plt.title("One-year carry and roll-down by maturity")
plt.xlabel("maturity (years)")
plt.show()

# %% [markdown]
# Roll-down is largest at intermediate maturities, where the curve is still steep and duration is already substantial; at the long end the curve is flat and roll-down is small. Total carry rises with maturity but flattens beyond ten years, while the break-even rise in yields, the carry per unit of duration, falls steadily with maturity. Per unit of interest rate risk, short and intermediate bonds therefore offer more carry than long bonds, which is why carry strategies often hold leveraged intermediate positions rather than unleveraged long ones.
#
# ## 5. A Taylor rule

# %%
def taylor_rule(r_star, inflation, target, output_gap):
    return r_star + inflation + 0.5 * (inflation - target) + 0.5 * output_gap


grid = pd.DataFrame({gap: [taylor_rule(0.02, pi, 0.02, gap) for pi in (0.01, 0.02, 0.03, 0.04, 0.05)]
                     for gap in (-0.03, -0.01, 0.0, 0.01)}, index=[0.01, 0.02, 0.03, 0.04, 0.05])
grid.index.name = "inflation \\ output gap"
grid

# %% [markdown]
# The case of Problem Set 10 (inflation 4%, gap $-1\%$) gives 6.5%. Because the prescription moves one and a half for one with inflation, small errors in measured inflation or in $r^*$ produce large differences in the implied policy path, which is why the rule frames a view rather than determining it.
#
# ## Exercises
#
# 1. Set $\kappa = 0$ (no crash exposure) and recompute the carry statistics. What happens to the skewness and to the premium, and what does this imply about the risk-based explanation?
# 2. Make the volatility shock persistent, $J_t = 0.7 J_{t-1} + \text{shock}$, and re-evaluate the scaling rule in Section 3.
# 3. Combine the carry factor with a currency momentum strategy (long currencies with positive past 3-month excess returns) and report the Sharpe ratio and skewness of a 50/50 combination.
