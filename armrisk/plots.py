"""Figures for the report (proposal Section 6, 'Planned outputs'). Static matplotlib.

Colour roles: ARM = series-1 blue, FRM = series-2 orange, third series = aqua.
Magnitude heat maps use one sequential blue ramp. Grids and axes are recessive.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eef4fc", "#9cc0ee", "#2a78d6", "#123f78"])


def style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
        "legend.frameon": False, "text.color": INK,
    })


def _color(name: str, k: int = 0) -> str:
    if "FRM" in name:
        return ORANGE
    return [BLUE, AQUA, "#6250d6"][k % 3]


def payment_paths(runs: dict, scenario: str, contracts: list[str], loan: int = 0, ax=None):
    """Representative borrower: payment and balance around the reset."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2)) if ax is None else (None, ax)
    for k, c in enumerate(contracts):
        r = runs[(c, scenario)]
        m = np.arange(1, r.cf.horizon + 1)
        axes[0].plot(m, r.cf.payment[loan], color=_color(c, k), label=c)
        axes[1].plot(m, r.cf.bal_open[loan] / 1e3, color=_color(c, k), label=c)
    for a in axes:
        a.axvline(61, color=INK2, lw=0.8, ls=":")
        a.set_xlabel("Loan month")
    axes[0].set_title(f"Monthly P&I payment — {scenario}")
    axes[0].set_ylabel("$ per month")
    axes[1].set_title("Outstanding balance")
    axes[1].set_ylabel("$ thousands")
    axes[0].legend(loc="upper left")
    return fig


def dti_distribution(runs: dict, scenario: str, contracts: list[str], months=(60, 62, 72)):
    style()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for k, c in enumerate(contracts):
        r = runs[(c, scenario)]
        q = np.nanquantile(r.X["dti_t"], [0.5, 0.9], axis=0)
        m = np.arange(1, r.cf.horizon + 1)
        ax.plot(m, q[0], color=_color(c, k), label=f"{c} median")
        ax.plot(m, q[1], color=_color(c, k), ls="--", lw=1.2, label=f"{c} 90th pct")
    for th in (0.43, 0.50):
        ax.axhline(th, color=INK2, lw=0.6)
    ax.set_title(f"Debt-to-income over the loan life — {scenario}")
    ax.set_xlabel("Loan month")
    ax.set_ylabel("DTI")
    ax.legend(fontsize=8)
    return fig


def scenario_bars(table: pd.DataFrame, metric: str = "loss_rate", contracts=None, title=None):
    """Grouped bars: metric by scenario for each contract."""
    style()
    t = table.pivot(index="scenario", columns="contract", values=metric)
    if contracts:
        t = t[contracts]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    n = t.shape[1]
    w = 0.8 / n
    x = np.arange(len(t))
    for k, c in enumerate(t.columns):
        ax.bar(x + (k - (n - 1) / 2) * w, t[c].values, w * 0.92, color=_color(c, k), label=c)
    ax.set_xticks(x, t.index, rotation=20, ha="right")
    ax.set_title(title or metric)
    if "rate" in metric:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2%}"))
    ax.legend()
    return fig


def loss_distribution(runs: dict, scenario: str, contracts: list[str], bins: int = 60):
    style()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    allL = np.concatenate([runs[(c, scenario)].sim.losses for c in contracts]) / 1e6
    edges = np.linspace(allL.min(), allL.max(), bins)
    for k, c in enumerate(contracts):
        L = runs[(c, scenario)].sim.losses / 1e6
        ax.hist(L, bins=edges, histtype="step", lw=1.6, color=_color(c, k), label=c)
        v = np.quantile(L, 0.99)
        ax.axvline(v, color=_color(c, k), lw=0.9, ls="--")
    ax.set_title(f"Portfolio loss distribution — {scenario} (dashed: 99% VaR)")
    ax.set_xlabel("Loss, $ millions")
    ax.set_ylabel("Simulations")
    ax.legend()
    return fig


def heatmap(seg: pd.DataFrame, title: str = "Expected loss rate by origination DTI × LTV", vmax=None):
    style()
    m = seg["loss_rate"].unstack("ltv")
    n = seg["n"].unstack("ltv")
    keep_r, keep_c = n.sum(axis=1) > 0, n.sum(axis=0) > 0
    m, n = m.loc[keep_r, keep_c], n.loc[keep_r, keep_c]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    im = ax.imshow(m.values, cmap=SEQ, aspect="auto", vmin=0, vmax=vmax)
    ax.grid(False)
    ax.set_xticks(range(m.shape[1]), [str(c) for c in m.columns], rotation=20)
    ax.set_yticks(range(m.shape[0]), [str(i) for i in m.index])
    ax.set_xlabel("Origination LTV")
    ax.set_ylabel("Origination DTI")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if n.values[i, j] > 0 and np.isfinite(m.values[i, j]):
                v = m.values[i, j]
                dark = v > np.nanmax(m.values) * 0.55
                ax.text(j, i, f"{v:.2%}\n(n={int(n.values[i, j])})", ha="center", va="center",
                        fontsize=7, color="white" if dark else INK)
    fig.colorbar(im, ax=ax, format=plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
    ax.set_title(title)
    return fig


def cap_comparison(runs: dict, scenario: str, contracts: list[str]):
    """Coupon path (median borrower) and cumulative defaults by month, per cap design."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for k, c in enumerate(contracts):
        r = runs[(c, scenario)]
        m = np.arange(1, r.cf.horizon + 1)
        axes[0].plot(m, np.median(r.cf.coupon, axis=0) * 100, color=_color(c, k), label=c)
        cum = np.cumsum(r.sim.default_month_hist) / (len(r.sim.losses) * r.cf.n_loans)
        axes[1].plot(m, cum * 100, color=_color(c, k), label=c)
    axes[0].set_title(f"Median coupon — {scenario}")
    axes[0].set_ylabel("%")
    axes[1].set_title("Cumulative default rate")
    axes[1].set_ylabel("% of loans")
    for a in axes:
        a.set_xlabel("Loan month")
    axes[0].legend()
    return fig


def sensitivity_plot(sens: pd.DataFrame, metric: str = "loss_rate", xlabel: str | None = None):
    style()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for k, (c, g) in enumerate(sens.groupby("contract")):
        ax.plot(g["value"], g[metric], marker="o", ms=5, color=_color(c, k), label=c)
    ax.set_xlabel(xlabel or sens["param"].iloc[0])
    ax.set_ylabel(metric)
    if "rate" in metric:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2%}"))
    ax.set_title(f"Sensitivity: {sens['param'].iloc[0]}")
    ax.legend()
    return fig


def calibration_plot(by_period: pd.DataFrame):
    """Realised vs predicted monthly default rate over calendar time (estimation sample)."""
    style()
    fig, ax = plt.subplots(figsize=(7, 3))
    x = by_period.index.to_timestamp() if hasattr(by_period.index, "to_timestamp") else by_period.index
    ax.plot(x, by_period["d"] / by_period["n"] * 100, color=BLUE, label="Realised")
    ax.plot(x, by_period["p"] * 100, color=ORANGE, label="Model (no systematic factor)")
    ax.set_ylabel("Monthly default rate, %")
    ax.set_title("Freddie Mac ARMs: realised vs predicted defaults")
    ax.legend()
    return fig
