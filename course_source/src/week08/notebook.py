# %% [markdown]
# # Week 8 worked examples: fixed-income and convertible arbitrage
#
# *Investment Strategies: Theory, Evidence and Implementation*
#
# The notebook (1) simulates a yield curve driven by level, slope and curvature factors and recovers them by principal components (Litterman and Scheinkman, 1991), (2) compares a 50/50 DV01-neutral butterfly with a PCA-neutral one, (3) simulates a liquidity spiral in the spirit of Brunnermeier and Pedersen (2009), (4) delta-hedges the option embedded in a convertible bond and checks the gamma P&L formula, and (5) unsmooths a hedge fund return series following Getmansky, Lo and Makarov (2004).

# %%
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")
rng = np.random.default_rng(seed=8)
plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# %% [markdown]
# ## 1. A three-factor yield curve and its principal components
#
# Daily yield changes at eight maturities are generated from Nelson-Siegel-type loadings: level (constant), slope (decaying with maturity) and curvature (hump-shaped), plus small maturity-specific noise. Curvature is given a mean-reverting level so that butterfly trades have something to converge to.

# %%
maturities = np.array([1, 2, 3, 5, 7, 10, 20, 30], dtype=float)


def nelson_siegel_loadings(m, tau=2.5):
    x = m / tau
    slope = (1 - np.exp(-x)) / x
    curvature = slope - np.exp(-x)
    return np.column_stack([np.ones_like(m), slope, curvature])


def simulate_yield_changes(n_days, rng, vols=(0.055, 0.045, 0.06), noise=0.005, kappa_curv=0.02):
    """Daily yield changes in percentage points; curvature level mean-reverts."""
    L = nelson_siegel_loadings(maturities)
    curv_level = 0.0
    dy = np.empty((n_days, maturities.size))
    curv_path = np.empty(n_days)
    for t in range(n_days):
        level, slope = rng.normal(0, vols[0]), rng.normal(0, vols[1])
        d_curv = -kappa_curv * curv_level + rng.normal(0, vols[2])
        curv_level += d_curv
        dy[t] = L @ np.array([level, slope, d_curv]) + rng.normal(0, noise, maturities.size)
        curv_path[t] = curv_level
    return dy, curv_path


dy, curv_path = simulate_yield_changes(2500, rng)


def pca(x):
    """Eigen-decomposition of the covariance matrix, sorted by explained variance."""
    vals, vecs = np.linalg.eigh(np.cov(x, rowvar=False))
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    vecs *= np.sign(vecs[0])          # sign convention: positive loading at the short end
    return vals, vecs


eigval, eigvec = pca(dy)
print("share of variance explained:", (eigval / eigval.sum())[:4].round(4))

plt.plot(maturities, eigvec[:, 0], marker="o", label="PC1 (level)")
plt.plot(maturities, eigvec[:, 1], marker="o", label="PC2 (slope)")
plt.plot(maturities, eigvec[:, 2], marker="o", label="PC3 (curvature)")
plt.axhline(0, color="k", lw=0.5)
plt.xlabel("maturity (years)")
plt.title("Principal component loadings")
plt.legend()
plt.show()

# %% [markdown]
# Three components explain almost all of the variance, and their loadings have the familiar shapes.
#
# ## 2. Butterflies: DV01-neutral versus PCA-neutral
#
# We use par bonds with modified duration approximated by $(1-(1+y)^{-m})/y$ at a 3% yield, which gives DV01 per 100 of face value. The body is the 5-year bond (one unit of DV01) and the wings are the 2-year and 10-year bonds. The 50/50 butterfly splits the body's DV01 equally; the PCA-neutral butterfly solves the PCA-neutrality conditions of the notes for zero exposure to PC1 and PC2.

# %%
def dv01_par(m, y=0.03):
    """DV01 per 100 face value of a par bond with annual coupons."""
    mod_dur = (1 - (1 + y) ** (-m)) / y
    return mod_dur * 100 * 0.0001


idx = {m: int(np.where(maturities == m)[0][0]) for m in (2, 5, 10)}
dv = np.array([dv01_par(m) for m in (2, 5, 10)])
body_dv01 = 1.0

# DV01 exposures (positive = long duration) for each leg
w_5050 = np.array([-0.5, 1.0, -0.5]) * body_dv01


def pca_neutral_dv01(eigvec, idx):
    """DV01 allocation to (2y, 5y, 10y) with zero PC1 and PC2 exposure and +1 in the body."""
    rows = [[eigvec[idx[m], k] for m in (2, 5, 10)] for k in (0, 1)]
    A = np.array(rows)
    # solve for wing DV01s given body = 1
    rhs = -A[:, 1]
    wings = np.linalg.solve(A[:, [0, 2]], rhs)
    return np.array([wings[0], 1.0, wings[1]])


w_pca = pca_neutral_dv01(eigvec, idx)
pd.DataFrame({"50/50 DV01 weights": w_5050, "PCA-neutral DV01 weights": w_pca,
              "DV01 per 100 face": dv}, index=["2y", "5y", "10y"])

# %%
def butterfly_pnl(weights_dv01, dy, idx):
    """Daily P&L in DV01 units: -sum(w_k * dy_k in basis points)."""
    dy_bp = 100 * dy[:, [idx[2], idx[5], idx[10]]]
    return -dy_bp @ weights_dv01


pcs = (dy - dy.mean(axis=0)) @ eigvec[:, :3]
rows = {}
for name, w in {"50/50": w_5050, "PCA-neutral": w_pca}.items():
    pnl = butterfly_pnl(w, dy, idx)
    rows[name] = {"daily P&L sd": pnl.std(),
                  "corr with PC1": np.corrcoef(pnl, pcs[:, 0])[0, 1],
                  "corr with PC2": np.corrcoef(pnl, pcs[:, 1])[0, 1],
                  "corr with PC3": np.corrcoef(pnl, pcs[:, 2])[0, 1]}
pd.DataFrame(rows).T

# %% [markdown]
# The 50/50 butterfly retains some exposure to the slope factor, because short yields move more than long yields in a slope shock. The PCA-neutral butterfly removes level and slope exposure, so its only systematic exposure is curvature; the remainder of its variance is the maturity-specific noise of the three bonds, which is why its correlation with PC3 is well below one. Since curvature mean-reverts in this simulation, a rule that buys the body when curvature is high and sells it when low can be backtested in the same way as the spread trades of Week 7 (Exercise 1).
#
# ## 3. A liquidity spiral
#
# A group of leveraged arbitrageurs holds $Q$ units of an asset at price $p$, with capital $K$. Lenders require a margin $m(\sigma)$ that rises with recent volatility, so the maximum position is $K/(m p)$. After an initial price shock, funds that exceed their limit sell, and each unit sold depresses the price by a price-impact coefficient. We iterate the process and compare constant margins with volatility-dependent margins.

# %%
def liquidity_spiral(shock, rounds, margin_fn, p0=100.0, q0=1.0, k0=10.0, impact=8.0):
    """Iterate forced selling after an initial price shock; returns price and position paths."""
    p, q, k = p0 * (1 + shock), q0, k0 + q0 * p0 * shock
    prices, positions, margins = [p0, p], [q0, q0], [margin_fn(0.0), margin_fn(abs(shock))]
    for _ in range(rounds):
        recent_move = abs(prices[-1] / prices[-2] - 1)
        m = margin_fn(max(recent_move, abs(shock) / 2))
        q_max = max(k, 0) / (m * p)
        sale = max(q - q_max, 0.0)
        new_p = p - impact * sale
        k += q * (new_p - p)
        q -= sale
        p = new_p
        prices.append(p); positions.append(q); margins.append(m)
    return np.array(prices), np.array(positions), np.array(margins)


constant_margin = lambda vol: 0.08
vol_margin = lambda vol: 0.08 + 3.0 * vol

for name, fn in {"constant margin": constant_margin, "volatility-linked margin": vol_margin}.items():
    pr, qs, ms = liquidity_spiral(-0.02, 12, fn)
    plt.plot(pr, marker="o", label=name)
    print(f"{name:26s}: final price {pr[-1]:.2f}, position {qs[-1]:.2f}, margin {ms[-1]:.3f}")
plt.title("Price path after a 2% shock")
plt.xlabel("round of forced selling")
plt.ylabel("price")
plt.legend()
plt.show()

# %% [markdown]
# The arbitrageurs start with leverage of 10 against a maximum of 12.5, so with constant margins the 2% loss is absorbed by their capital cushion and no forced sales occur. When margins rise with volatility, the same shock raises the margin requirement above what the reduced capital can support; the resulting sales depress the price, which reduces capital further and forces more sales. A 2% fundamental shock becomes a price decline of about four times that size and most of the position is liquidated. This is the interaction of loss and margin spirals described by Brunnermeier and Pedersen (2009).
#
# ## 4. Delta-hedging a convertible bond
#
# We approximate the convertible as a bond floor plus ten call options with strike 10.5, two years to maturity, priced at an implied volatility of 30%. The arbitrageur buys the convertible and delta-hedges daily for one year. We simulate share prices with realised volatility of 20%, 30% and 40% and compare the hedged P&L with the gamma formula $\sum_t \tfrac12\Gamma_t S_t^2(\sigma_r^2 - \sigma_i^2)\Delta t$.

# %%
def bs_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_delta_gamma(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return norm.cdf(d1), norm.pdf(d1) / (S * sigma * np.sqrt(T))


def hedged_option_pnl(sigma_real, sigma_impl, rng, n_paths=2000, S0=9.0, K=10.5, T=2.0, r=0.02,
                      ratio=10, days=252):
    """P&L of long `ratio` calls delta-hedged daily at implied vol, and the gamma approximation."""
    dt = 1 / 252
    S = np.full(n_paths, S0)
    cash = -ratio * bs_call(S, K, T, r, sigma_impl)
    delta, _ = bs_delta_gamma(S, K, T, r, sigma_impl)
    cash += ratio * delta * S
    approx = np.zeros(n_paths)
    for d in range(1, days + 1):
        _, gamma = bs_delta_gamma(S, K, T - (d - 1) * dt, r, sigma_impl)
        approx += 0.5 * ratio * gamma * S**2 * (sigma_real**2 - sigma_impl**2) * dt
        S = S * np.exp((r - 0.5 * sigma_real**2) * dt + sigma_real * np.sqrt(dt) * rng.standard_normal(n_paths))
        cash *= np.exp(r * dt)
        new_delta, _ = bs_delta_gamma(S, K, T - d * dt, r, sigma_impl)
        cash += ratio * (new_delta - delta) * S
        delta = new_delta
    value = ratio * bs_call(S, K, T - days * dt, r, sigma_impl) - ratio * delta * S + cash
    return value, approx


rows = {}
for sr in (0.20, 0.30, 0.40):
    pnl, approx = hedged_option_pnl(sr, 0.30, rng)
    rows[f"realised vol {sr:.0%}"] = {"mean hedged P&L": pnl.mean(), "sd": pnl.std(),
                                       "mean gamma approximation": approx.mean(),
                                       "share of paths with profit": np.mean(pnl > 0)}
pd.DataFrame(rows).T

# %% [markdown]
# The hedged position makes money on average when realised volatility exceeds the 30% implied volatility and loses when it falls short, as the gamma formula predicts. The dispersion of outcomes reflects the path dependence of gamma P&L: profits accrue mainly when the share price stays near the strike, where gamma is high. In practice the arbitrageur also earns the coupon and the short rebate, and bears credit, financing and implied-volatility risk, none of which is modelled here.
#
# ## 5. Return smoothing and unsmoothing
#
# We generate 20 years of true monthly returns with a Sharpe ratio of 0.6 and report them through the smoothing filter $R^o_t = 0.6R_t + 0.3R_{t-1} + 0.1R_{t-2}$ of Problem Set 8. We then estimate an MA(2) model on the reported returns, normalise its coefficients to sum to one as in Getmansky, Lo and Makarov (2004), and recover the true volatility.

# %%
def smooth(r, theta):
    out = np.convolve(r, theta)[: len(r)]
    return out[len(theta) - 1:]


def unsmooth_ma2(reported):
    """Estimate theta_0..theta_2 by MA(2) and return normalised thetas and implied true volatility."""
    fit = ARIMA(reported, order=(0, 0, 2), trend="c").fit()
    b = np.r_[1.0, fit.maparams]
    theta = b / b.sum()
    true_sd = reported.std(ddof=1) / np.sqrt(np.sum(theta**2))
    return theta, true_sd


true = rng.normal(0.006, 0.006 / (0.6 / np.sqrt(12)), 242)
reported = smooth(true, np.array([0.6, 0.3, 0.1]))
theta_hat, sd_hat = unsmooth_ma2(reported)

sr = lambda x, sd=None: np.sqrt(12) * np.mean(x) / (np.std(x, ddof=1) if sd is None else sd)
pd.Series({
    "true Sharpe": sr(true[2:]),
    "reported Sharpe": sr(reported),
    "unsmoothed Sharpe": sr(reported, sd_hat),
    "reported autocorrelation (lag 1)": pd.Series(reported).autocorr(1),
    "theta_0 estimate": theta_hat[0], "theta_1 estimate": theta_hat[1], "theta_2 estimate": theta_hat[2],
})

# %% [markdown]
# Smoothing inflates the reported Sharpe ratio by roughly the factor 1.47 computed analytically in Problem Set 8, and the MA(2) correction largely removes the bias.
#
# ## Exercises
#
# 1. Backtest a curvature trade: each day, if the cumulative PC3 score is more than two standard deviations above its 250-day mean, hold the PCA-neutral butterfly in the direction that profits from mean reversion. Report the Sharpe ratio.
# 2. In Section 3, vary the price-impact coefficient and find the value at which the volatility-linked margin causes the position to be fully liquidated.
# 3. In Section 4, hedge weekly instead of daily. How do the mean and the dispersion of the hedged P&L change?
