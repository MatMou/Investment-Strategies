# %% [markdown]
# # Week 3 worked examples: valuation, value and growth
#
# *Investment Strategies: Theory, Evidence and Implementation*
#
# The notebook implements the three present value models of the notes, verifies that they agree when their inputs are consistent, studies the sensitivity of a DCF valuation, and simulates a market in which investors extrapolate past earnings growth. In that market a value strategy earns a premium that comes from mispricing, and the premium disappears when investors forecast growth correctly, which illustrates the argument of Lakonishok, Shleifer and Vishny (1994).

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(seed=3)
plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# %% [markdown]
# ## 1. Three models, one value
#
# We forecast a firm explicitly for five years and assume constant growth afterwards. Earnings are $E_t = \mathit{ROE}_t B_{t-1}$, dividends $D_t = (1-b_t)E_t$, and book equity follows clean surplus, $B_t = B_{t-1} + E_t - D_t$. After year 5 the firm earns a constant return on equity and retains a constant fraction, so dividends grow at $g = b \cdot \mathit{ROE}$.

# %%
def forecast_firm(b0, roe_path, retention_path):
    """Explicit forecast of book equity, earnings and dividends under clean surplus."""
    book, earnings, dividends = [b0], [], []
    for roe, b in zip(roe_path, retention_path):
        e = roe * book[-1]
        d = (1 - b) * e
        earnings.append(e)
        dividends.append(d)
        book.append(book[-1] + e - d)
    return np.array(book), np.array(earnings), np.array(dividends)


def ddm_value(dividends, next_dividend, r, g_terminal):
    """Present value of explicit dividends plus a Gordon terminal value.

    next_dividend is the first dividend after the explicit horizon."""
    t = np.arange(1, dividends.size + 1)
    terminal = next_dividend / (r - g_terminal)
    return np.sum(dividends / (1 + r) ** t) + terminal / (1 + r) ** dividends.size


def residual_income_value(book, earnings, r, roe_terminal, g_terminal):
    """Residual income model with a growing perpetuity of residual income after the horizon."""
    t = np.arange(1, earnings.size + 1)
    ri = earnings - r * book[:-1]
    ri_next = (roe_terminal - r) * book[-1]
    terminal = ri_next / (r - g_terminal)
    return book[0] + np.sum(ri / (1 + r) ** t) + terminal / (1 + r) ** earnings.size


r = 0.09
roe = np.array([0.18, 0.16, 0.14, 0.13, 0.12])
retention = np.array([0.6, 0.6, 0.5, 0.5, 0.5])
roe_inf, ret_inf = 0.12, 0.5
g_inf = roe_inf * ret_inf

book, earn, div = forecast_firm(20.0, roe, retention)
# Dividend in year 6 must be consistent with the terminal assumptions:
div6 = (1 - ret_inf) * roe_inf * book[-1]
ddm = ddm_value(div, div6, r, g_inf)
rim = residual_income_value(book, earn, r, roe_inf, g_inf)

pd.DataFrame({"book (start)": book[:-1], "earnings": earn, "dividends": div,
              "residual income": earn - r * book[:-1]}, index=range(1, 6))

# %%
print(f"terminal growth g = {g_inf:.3f}")
print(f"DDM value:             {ddm:.4f}")
print(f"Residual income value: {rim:.4f}")
print(f"Price-to-book:         {rim / book[0]:.3f}")

# %% [markdown]
# The two values agree exactly. The agreement depends on clean surplus accounting and on consistent terminal assumptions: the year-6 dividend and the terminal residual income must both be derived from the same return on equity and retention rate. When analysts make terminal assumptions independently for each model, they obtain different values, which reveals an inconsistency in the inputs rather than a difference between the models.

# %% [markdown]
# ## 2. Sensitivity of a two-stage DCF
#
# Problem Set 3 values a firm whose free cash flow grows at 10% for five years and at a terminal rate thereafter. The table below shows value per share across discount rates and terminal growth rates.

# %%
def two_stage_dcf(fcf0, g_high, years_high, g_terminal, wacc):
    """Enterprise value of a two-stage free cash flow model."""
    t = np.arange(1, years_high + 1)
    fcf = fcf0 * (1 + g_high) ** t
    terminal = fcf[-1] * (1 + g_terminal) / (wacc - g_terminal)
    return np.sum(fcf / (1 + wacc) ** t) + terminal / (1 + wacc) ** years_high


waccs = np.arange(0.07, 0.111, 0.005)
growths = np.arange(0.01, 0.041, 0.005)
grid = pd.DataFrame([[(two_stage_dcf(100, 0.10, 5, g, w) - 400) / 50 for g in growths] for w in waccs],
                    index=[f"{w:.1%}" for w in waccs], columns=[f"{g:.1%}" for g in growths])
grid.index.name = "WACC \\ g"
grid.round(2)

# %%
fig, ax = plt.subplots(figsize=(7, 4.5))
im = ax.imshow(grid.values, cmap="viridis", aspect="auto")
ax.set_xticks(range(len(growths)), grid.columns)
ax.set_yticks(range(len(waccs)), grid.index)
ax.set_xlabel("terminal growth")
ax.set_ylabel("WACC")
ax.set_title("Value per share")
fig.colorbar(im)
plt.show()

# %% [markdown]
# Value per share in the base case (9%, 3%) is 38.22, but the plausible range spans more than a factor of two. The terminal value accounts for close to 80% of enterprise value, so the valuation is mostly a statement about the long-run spread between the discount rate and growth.

# %% [markdown]
# ## 3. Extrapolation and the value premium
#
# We simulate 1,000 firms over 60 years. Each firm's log earnings growth is $\Delta e_{it} = \bar g + f_t + x_{it}$, where $f_t$ is a common shock and $x_{it}$ is a firm-specific component that follows an AR(1) process with coefficient $\phi = 0.4$. Investors price each firm as the present value of expected dividends, but they believe the persistence of $x_{it}$ is $\phi_{\text{perceived}}$. When $\phi_{\text{perceived}} > \phi$, investors extrapolate: firms with recent high growth are overpriced. We compare $\phi_{\text{perceived}} = 0.4$ (rational) with $\phi_{\text{perceived}} = 0.55$ (mildly extrapolative).

# %%
def price_multiple(x, phi_perceived, g_bar, r, payout, horizon=200):
    """Price per unit of current earnings given perceived persistence of growth shocks."""
    h = np.arange(1, horizon + 1)
    cum_phi = phi_perceived * (1 - phi_perceived**h) / (1 - phi_perceived)   # sum_{k=1}^h phi^k
    growth = np.exp(np.outer(x, cum_phi) + h * g_bar)
    return payout * np.sum(growth / (1 + r) ** h, axis=1)


def simulate_value_strategy(phi, phi_perceived, n_firms, n_years, rng, g_bar=0.02, r=0.07,
                            payout=0.5, x_vol=0.06, f_vol=0.04):
    """Simulate earnings and prices and return yearly quintile portfolio returns sorted on E/P."""
    x = rng.normal(0, x_vol / np.sqrt(1 - phi**2), n_firms)
    log_e = rng.normal(0, 0.5, n_firms)
    quintile_returns = []
    for _ in range(n_years):
        e = np.exp(log_e)
        price = e * price_multiple(x, phi_perceived, g_bar, r, payout)
        ep = e / price
        x_new = phi * x + rng.normal(0, x_vol, n_firms)
        f = rng.normal(0, f_vol)
        log_e_new = log_e + g_bar + f + x_new
        e_new = np.exp(log_e_new)
        price_new = e_new * price_multiple(x_new, phi_perceived, g_bar, r, payout)
        ret = (price_new + payout * e_new) / price - 1
        bins = pd.qcut(ep, 5, labels=False)
        quintile_returns.append([ret[bins == q].mean() for q in range(5)])
        x, log_e = x_new, log_e_new
    cols = ["Q1 (growth)", "Q2", "Q3", "Q4", "Q5 (value)"]
    return pd.DataFrame(quintile_returns, columns=cols)


rational = simulate_value_strategy(0.4, 0.4, 1000, 60, rng)
extrap = simulate_value_strategy(0.4, 0.55, 1000, 60, rng)

summary = pd.DataFrame({"rational": rational.mean(), "extrapolative": extrap.mean()})
summary.loc["value minus growth"] = [
    (rational["Q5 (value)"] - rational["Q1 (growth)"]).mean(),
    (extrap["Q5 (value)"] - extrap["Q1 (growth)"]).mean()]
summary

# %%
fig, ax = plt.subplots()
ax.plot(np.cumprod(1 + extrap["Q5 (value)"] - extrap["Q1 (growth)"]), label="extrapolative pricing")
ax.plot(np.cumprod(1 + rational["Q5 (value)"] - rational["Q1 (growth)"]), label="rational pricing")
ax.set_title("Cumulative value-minus-growth return (long-short, simulated)")
ax.set_xlabel("year")
ax.legend()
plt.show()

# %% [markdown]
# Under rational pricing all quintiles earn approximately the required return of 7% plus a small convexity term, and the value-minus-growth spread is close to zero. Under extrapolation, value stocks earn substantially more than growth stocks, because investors are repeatedly surprised as growth reverts to the mean. The premium is a mispricing: it carries no extra exposure to the common shock $f_t$, since every firm loads equally on it. The long-short return is also unrealistically smooth, because the only firm-specific risk in the model is the growth shock, which diversifies across 200 firms per quintile; real value portfolios are exposed to common shifts in investor sentiment that this simple model omits.
#
# A risk-based model would instead generate the premium by making value firms more exposed to the common shock. Problem Set 3 asks which empirical tests can distinguish the two mechanisms.
#
# ## Exercises
#
# 1. Make the residual income terminal assumptions inconsistent (for example, set the terminal ROE to 0.13 in the RIM only) and measure the gap between the two values.
# 2. In Section 3, vary $\phi_{\text{perceived}}$ from 0.4 to 0.95 and plot the value-minus-growth spread. Is the relation monotonic?
# 3. Modify the simulation so that value firms load more heavily on the common shock $f_t$ while pricing is rational. Does a value premium appear, and how does its correlation with $f_t$ differ from the extrapolative case?
