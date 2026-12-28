"""Charts for the portfolio notebooks (20, 457, 752, 2385, 4295 stocks).

Run from the folder that holds the notebooks' data folders:
    pip install numpy pandas matplotlib cvxpy
    python annealer_charts.py
All times and portfolio values are copied from the saved notebook outputs.
The frontier lines are recomputed from the price CSVs the notebooks saved.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

N = [20, 457, 752, 2385, 4295]
nan = np.nan

# ---------------- runtimes in seconds (nan = no saved run) ----------------
TIMES = {
    "D-Wave SA, QUBO":       [0.70, 46.3, 160.2, 184.9, 507.9],   # reads: 1000,1000,1000,100,100
    "Mean-field Ising":      [1.73, 2.21, 17.87, 17.77, 55.41],     # runs: 10000(C),1000(C),1000(Py),16(Py),16(Py)
    "Own SA, QUBO":          [0.126, 13.59, 32.29, 15.24, 44.20], # 128 chains x 150 sweeps
}

# ---------------- portfolios: (label, volatility %, return %, marker) ------
PORTFOLIOS = {
    20:   [("Max-Sharpe (Markowitz)", 21.02, 22.72, "*"), ("Annealer, k=6", 20.75, 22.26, "o")],
    457:  [("Max-Sharpe (Markowitz)", 17.72, 33.53, "*"), ("Mean-field, k=10", 17.32, 31.81, "o")],
    752:  [("Max-Sharpe (Markowitz)", 21.75, 44.75, "*"), ("Mean-field, k=15", 19.99, 36.84, "o")],
    2385: [("Max-Sharpe (Markowitz)", 7.75, 26.34, "*"), ("Mean-field, k=100", 8.91, 27.76, "o")],
    4295: [("Max-Sharpe (Markowitz)", 6.48, 90.83, "*"), ("Mean-field, k=100", 6.55, 75.93, "o")],
}

# price files: the first that exists AND has the right number of stocks is used
PRICES = {
    20:   ["us_stock_data/adj_close_wide.csv"],
    457:  ["us_stock_data_500/adj_close_wide_500.csv"],
    752:  ["us_stock_data_1000/adj_close_wide_1000.csv"],
    2385: ["adj_close_wide_2385.csv", "us_stock_data_5000/adj_close_wide_5000.csv"],
    4295: ["adj_close_wide_4295.csv", "us_stock_data_5000/adj_close_wide_5000.csv"],
}
START = {20: "2000-01-01", 457: "2015-01-01", 752: "2015-01-01", 2385: "2015-01-01", 4295: "2024-12-01"}
CAP = 0.30


def load_returns(n):
    for path in PRICES[n]:
        if not os.path.exists(path):
            continue
        p = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
        if p.shape[1] != n:
            print(f"{path}: {p.shape[1]} stocks, not {n} - skipped")
            continue
        return p.loc[START[n]:"2025-12-31"].pct_change().iloc[1:].dropna().to_numpy()
    return None


def frontier(R, points=20, max_return=None):
    """Long-only efficient frontier, weight cap 30 %. Returns (volatility %, return %)."""
    import cvxpy as cp
    T, n = R.shape
    mu = R.mean(axis=0) * 252
    X = R - R.mean(axis=0)
    ridge = 0.0
    if n >= T:                               # Ledoit-Wolf shrinkage, as in the notebook
        G = X @ X.T                          # T x T, same Frobenius norm as X'X
        m = np.trace(G) / T / n
        s2 = np.sum(G ** 2) / T ** 2
        d2 = s2 - n * m ** 2
        b2 = min((np.sum(np.sum(X ** 2, axis=1) ** 2) - T * s2) / T ** 2, d2)
        sh = b2 / d2
        A = X * np.sqrt((1 - sh) * 252 / T)
        ridge = sh * m * 252
    else:
        A = np.linalg.qr(X * np.sqrt(252 / (T - 1)), mode="r")

    w = cp.Variable(n)
    target = cp.Parameter()
    var = cp.sum_squares(A @ w) + ridge * cp.sum_squares(w)
    base = [cp.sum(w) == 1, w >= 0, w <= CAP]
    low = cp.Problem(cp.Minimize(var), base)
    low.solve(solver=cp.CLARABEL)
    r_min = mu @ w.value
    top = np.sort(mu)[::-1]
    r_max = CAP * top[:3].sum() + (1 - 3 * CAP) * top[3]
    if max_return is not None:
        r_max = min(r_max, max_return)
    prob = cp.Problem(cp.Minimize(var), base + [mu @ w >= target])
    vol, ret = [], []
    for t in np.linspace(r_min, r_max - 1e-6, points):
        target.value = t
        prob.solve(solver=cp.CLARABEL)
        if w.value is not None:
            vol.append(100 * np.sqrt(prob.value))
            ret.append(100 * (mu @ w.value))
    return np.array(vol), np.array(ret)


def chart_time_vs_stocks():
    fig, ax = plt.subplots(figsize=(11, 6))
    for name, t in TIMES.items():
        t = np.array(t)
        ok = ~np.isnan(t)
        ax.plot(np.array(N)[ok], t[ok], marker="o", lw=2, label=name)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(N, [str(n) for n in N]); ax.minorticks_off()
    ax.set_xlabel("Number of stocks (log scale)"); ax.set_ylabel("Runtime, seconds (log scale)")
    ax.set_title("Annealer runtime vs number of stocks\n(read/run counts differ between sizes)")
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig("chart1_time_vs_stocks.png", dpi=200)


def chart_frontiers():
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    for ax, n in zip(axes.flat, N):
        R = load_returns(n)
        if R is not None:
            print(f"computing frontier for {n} stocks ...")
            limit = 0.80 if n == 752 else None   # stop at 80 % return so the portfolios stay visible
            ax.plot(*frontier(R, max_return=limit), color="red", lw=2, label="Efficient frontier")
        else:
            ax.text(.5, .5, "price CSV not found:\nfrontier not drawn", transform=ax.transAxes,
                    ha="center", va="center", color="gray")
        for label, v, r, m in PORTFOLIOS[n]:
            ax.scatter(v, r, marker=m, s=220 if m == "*" else 90, label=label, zorder=3)
        period = {20: "2000-2025", 4295: "2025 only"}.get(n, "2015-2025")
        ax.set_title(f"{n} stocks ({period})")
        ax.set_xlabel("Annualised volatility %"); ax.set_ylabel("Annualised return %")
        ax.margins(.25); ax.grid(alpha=.3); ax.legend(fontsize=8)
    axes.flat[-1].axis("off")
    fig.suptitle("Efficient frontier and best portfolios (in-sample)", fontsize=15)
    fig.tight_layout(); fig.savefig("chart2_efficient_frontier.png", dpi=200)


def chart_time_vs_annealer():
    fig, ax = plt.subplots(figsize=(13, 6))
    x, width = np.arange(len(TIMES)), 0.16
    table = np.array(list(TIMES.values()))
    for i, n in enumerate(N):
        bars = ax.bar(x + (i - 2) * width, table[:, i], width, label=f"{n} stocks")
        ax.bar_label(bars, labels=["" if np.isnan(v) else f"{v:.3g}" for v in table[:, i]],
                     fontsize=7, rotation=90, padding=2)
    ax.set_yscale("log"); ax.set_ylim(0.02, 3000)
    ax.set_xticks(x, [k.replace(", ", "\n") for k in TIMES])
    ax.set_ylabel("Runtime, seconds (log scale)")
    ax.set_title("Runtime by annealer (missing bar = no saved run)")
    ax.grid(axis="y", alpha=.3); ax.legend(ncol=5)
    fig.tight_layout(); fig.savefig("chart3_time_vs_annealer.png", dpi=200)


if __name__ == "__main__":
    chart_time_vs_stocks()
    chart_frontiers()
    chart_time_vs_annealer()
    plt.show()