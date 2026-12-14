# %% [markdown]
# # Week 4 worked examples: the theory of active management
#
# *Investment Strategies: Theory, Evidence and Implementation*
#
# The notebook verifies the main results of the Week 4 notes by simulation: (1) Treynor and Black (1973) weights and the fundamental law $IR \approx IC\sqrt{BR}$ of Grinold (1989); (2) the effect of correlated bets on effective breadth; and (3) the loss of information caused by a long-only constraint, measured by the transfer coefficient of Clarke, de Silva and Thorley (2002).

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(seed=4)
plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# %% [markdown]
# ## 1. Signals with a known information coefficient
#
# Each month, $N$ stocks have residual returns $\varepsilon_i = \omega_i\theta_i$ with $\theta_i \sim N(0,1)$. The manager observes a score $z_i = IC\cdot\theta_i + \sqrt{1-IC^2}\,\eta_i$, so that the correlation between score and standardised residual return is exactly $IC$. Alphas are refined as $\alpha_i = \omega_i \cdot IC \cdot z_i$ and positions follow Treynor and Black, $w_i \propto \alpha_i/\omega_i^2$, scaled to a target ex ante tracking error.

# %%
def draw_signals(n_stocks, ic, rng):
    """Standardised residual returns and scores with correlation ic."""
    theta = rng.standard_normal(n_stocks)
    z = ic * theta + np.sqrt(1 - ic**2) * rng.standard_normal(n_stocks)
    return theta, z


def treynor_black_weights(alpha, omega, target_te):
    """Active weights proportional to alpha/omega^2, scaled to a target tracking error."""
    raw = alpha / omega**2
    te = np.sqrt(np.sum(raw**2 * omega**2))
    return raw * target_te / te


def simulate_active_returns(n_stocks, ic, n_periods, rng, target_te=0.05 / np.sqrt(12)):
    """Monthly active returns of a Treynor-Black portfolio built from noisy scores."""
    omega = rng.uniform(0.15, 0.45, n_stocks) / np.sqrt(12)
    out = np.empty(n_periods)
    for t in range(n_periods):
        theta, z = draw_signals(n_stocks, ic, rng)
        alpha = omega * ic * z
        w = treynor_black_weights(alpha, omega, target_te)
        out[t] = w @ (omega * theta)
    return out


ic, n_stocks, years = 0.02, 300, 30
active = simulate_active_returns(n_stocks, ic, 12 * years, rng)
ir_hat = np.sqrt(12) * active.mean() / active.std(ddof=1)
print(f"breadth per year: {12 * n_stocks}")
print(f"fundamental law IR: {ic * np.sqrt(12 * n_stocks):.3f}")
print(f"simulated IR:       {ir_hat:.3f}")
print(f"realised tracking error: {np.sqrt(12) * active.std(ddof=1):.4f}")

# %% [markdown]
# The simulated information ratio is close to the theoretical value. The next cell repeats the experiment for different numbers of stocks and information coefficients.

# %%
rows = []
for ic_ in (0.01, 0.02, 0.05):
    for n in (25, 50, 100, 200, 400):
        sims = [simulate_active_returns(n, ic_, 120, rng) for _ in range(20)]
        ir = np.mean([np.sqrt(12) * s.mean() / s.std(ddof=1) for s in sims])
        rows.append({"IC": ic_, "N": n, "theory": ic_ * np.sqrt(12 * n), "simulated (mean of 20)": ir})
law = pd.DataFrame(rows)

for ic_, grp in law.groupby("IC"):
    plt.plot(grp["N"], grp["theory"], ls="--", color="grey")
    plt.plot(grp["N"], grp["simulated (mean of 20)"], marker="o", label=f"IC = {ic_}")
plt.xscale("log")
plt.xlabel("stocks forecast each month")
plt.ylabel("information ratio")
plt.title("Fundamental law: simulation (markers) and theory (dashed)")
plt.legend()
plt.show()
law.pivot(index="N", columns="IC", values=["theory", "simulated (mean of 20)"])

# %% [markdown]
# For large IC and large breadth the simulated values fall slightly short of the theory, because the derivation treats $\sum z_i^2$ as exactly $N$ and ignores the second-order terms that matter when $IC\sqrt{BR}$ is large. For realistic ICs the approximation is excellent.
#
# ## 2. Correlated bets and effective breadth
#
# If each of $N$ bets has expected payoff $IC$ per unit of risk and pairwise correlation $\rho$, the equally weighted combination has a per-period information ratio of $IC\sqrt{N/(1+(N-1)\rho)}$. The effective number of bets saturates at $1/\rho$.

# %%
def correlated_bets_ir(ic, n_bets, rho, n_periods, rng):
    """Per-period IR of an equal-weighted portfolio of correlated bets."""
    common = rng.standard_normal((n_periods, 1))
    idio = rng.standard_normal((n_periods, n_bets))
    payoff = ic + np.sqrt(rho) * common + np.sqrt(1 - rho) * idio
    port = payoff.mean(axis=1)
    return port.mean() / port.std(ddof=1)


ns = np.array([1, 5, 10, 25, 50, 100, 250, 500, 1000])
for rho in (0.0, 0.01, 0.05):
    sim = [correlated_bets_ir(0.02, n, rho, 20_000, rng) for n in ns]
    plt.plot(ns, sim, marker="o", label=f"simulated, rho = {rho}")
    plt.plot(ns, 0.02 * np.sqrt(ns / (1 + (ns - 1) * rho)), ls="--", color="grey")
plt.xscale("log")
plt.xlabel("number of bets per period")
plt.ylabel("per-period information ratio")
plt.title("Correlation limits breadth (IC = 0.02)")
plt.legend()
plt.show()

# %% [markdown]
# With $\rho = 0.01$, a thousand bets are worth about ninety independent ones, which is the calculation of Problem Set 4, Question 2(c). Diversifying across genuinely different signals is therefore worth more than adding stocks to the same signal.
#
# ## 3. The long-only constraint and the transfer coefficient
#
# We now hold a benchmark of 500 stocks with capitalisation weights, many of which are small. The unconstrained active weights are the Treynor and Black weights. A simple long-only implementation sets negative total weights to zero and rescales the remaining active weights so that the portfolio is fully invested. We compute the transfer coefficient, the cross-sectional correlation between the risk-adjusted forecasts $\alpha_i/\omega_i$ and the risk-adjusted active weights $a_i\omega_i$, and compare information ratios at the same tracking error.

# %%
def long_only_active(benchmark, active):
    """Truncate total weights at zero and rescale to full investment; return active weights."""
    w = np.maximum(benchmark + active, 0.0)
    w /= w.sum()
    return w - benchmark


def transfer_coefficient(alpha, omega, active):
    return np.corrcoef(alpha / omega, active * omega)[0, 1]


def scale_to_te(active, omega, target_te):
    return active * target_te / np.sqrt(np.sum(active**2 * omega**2))


n, ic, months = 500, 0.015, 240
cap = rng.lognormal(0, 1.3, n)
bench = cap / cap.sum()
omega = rng.uniform(0.15, 0.45, n) / np.sqrt(12)
target = 0.04 / np.sqrt(12)

ret_u, ret_lo, tcs = [], [], []
for t in range(months):
    theta, z = draw_signals(n, ic, rng)
    alpha = omega * ic * z
    a_u = treynor_black_weights(alpha, omega, target)
    # find the long-only portfolio whose tracking error matches the target by scaling the raw tilt
    a_lo = long_only_active(bench, 3 * a_u)
    a_lo = scale_to_te(a_lo, omega, target)
    tcs.append(transfer_coefficient(alpha, omega, a_lo))
    resid = omega * theta
    ret_u.append(a_u @ resid)
    ret_lo.append(a_lo @ resid)

ret_u, ret_lo = np.array(ret_u), np.array(ret_lo)
pd.DataFrame({
    "IR": [np.sqrt(12) * r.mean() / r.std(ddof=1) for r in (ret_u, ret_lo)],
    "transfer coefficient": [1.0, np.mean(tcs)],
    "theory TC * IC * sqrt(BR)": [ic * np.sqrt(12 * n), np.mean(tcs) * ic * np.sqrt(12 * n)],
}, index=["unconstrained", "long-only"])

# %%
theta, z = draw_signals(n, ic, rng)
alpha = omega * ic * z
a_u = treynor_black_weights(alpha, omega, target)
a_lo = scale_to_te(long_only_active(bench, 3 * a_u), omega, target)
plt.scatter(alpha / omega, a_u * omega, s=6, alpha=0.5, label="unconstrained")
plt.scatter(alpha / omega, a_lo * omega, s=6, alpha=0.5, label="long-only")
plt.xlabel("risk-adjusted forecast alpha/omega")
plt.ylabel("risk-adjusted active weight a*omega")
plt.title("Information lost to the long-only constraint")
plt.legend()
plt.show()

# %% [markdown]
# The unconstrained weights lie on a straight line, so the transfer coefficient is one. Under the long-only constraint, negative views on small stocks are truncated, and the scatter flattens in the left half of the chart. The transfer coefficient and the information ratio fall roughly in proportion, as the extended fundamental law $IR \approx TC \cdot IC\sqrt{BR}$ of the notes predicts.
#
# ## Exercises
#
# 1. Replace the capitalisation-weighted benchmark in Section 3 by an equal-weighted one. How does the transfer coefficient change, and why?
# 2. Allow the long-only portfolio a 130/30 structure (total short positions up to 30% of capital) and measure the gain in transfer coefficient.
# 3. Make the IC itself random from month to month, with mean 0.02 and standard deviation 0.05. How does this affect the realised IR relative to the fundamental law?
