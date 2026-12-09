"""Macro paths over months 0..T: reference index, house prices, unemployment, income.

Two families:
1. Proposal scenarios (Section 5): stylised shocks layered on REAL starting values
   (current 30-day average SOFR etc. from FRED). Magnitudes are stress assumptions.
2. Federal Reserve DFAST scenarios: the official quarterly paths for unemployment,
   short rates and house prices, interpolated to months and placed so the stress
   hits around the first reset.

Note: the Fed's severely adverse scenario is a demand-driven recession, so short
rates FALL. ARMs then reset down, which partly offsets the downturn. A rate-up
recession (stagflation) is the adverse case for ARMs, so we also build a hybrid:
Fed unemployment + house prices, combined with a rate increase.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class MacroPath:
    name: str
    index: np.ndarray          # (T+1,) reference index, decimal
    hpi_ratio: np.ndarray      # (T+1,) home value relative to origination
    d_unemp: np.ndarray        # (T+1,) unemployment change since origination, pp
    income_mult: np.ndarray    # (T+1,) aggregate income multiplier
    job_loss_frac: float = 0.0     # share of borrowers hit by an idiosyncratic income loss
    job_loss_size: float = 0.0     # income lost while unemployed
    job_loss_start: int = 0
    job_loss_months: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def horizon(self) -> int:
        return len(self.index) - 1

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"index": self.index, "hpi_ratio": self.hpi_ratio,
                             "d_unemp": self.d_unemp, "income_mult": self.income_mult})


def _ramp(T: int, start: int, months: int, size: float) -> np.ndarray:
    """0 before ``start``, linear to ``size`` over ``months``, then flat. Shape (T+1,)."""
    t = np.arange(T + 1)
    if months <= 0:
        return np.where(t >= start, size, 0.0)
    return size * np.clip((t - start + 1) / months, 0.0, 1.0)


def flat(name: str, index0: float, T: int) -> MacroPath:
    one = np.ones(T + 1)
    return MacroPath(name, index0 * one, one.copy(), np.zeros(T + 1), one.copy())


def proposal_scenarios(index0: float, T: int = 120, shock_month: int = 58) -> dict[str, MacroPath]:
    """The six scenarios of proposal Section 5.

    ``shock_month``: month the rate shock is in place. With a 2-month lookback the first
    reset (month 61) observes the index at month 59, so 58 means the first reset sees it.
    Unemployment changes (d_unemp) are ASSUMPTIONS added so that an estimated hazard,
    which uses unemployment rather than individual income, responds to income stress.
    """
    s = shock_month
    out = {}
    out["baseline"] = flat("baseline", index0, T)

    for nm, bp in [("moderate_reset", 0.02), ("severe_reset", 0.04)]:
        p = flat(nm, index0, T)
        p.index = index0 + _ramp(T, s, 0, bp)
        out[nm] = p

    p = flat("joint_downturn", index0, T)
    p.index = index0 + _ramp(T, s, 0, 0.03)
    p.hpi_ratio = 1 - _ramp(T, s - 6, 18, 0.20)
    p.income_mult = 1 - _ramp(T, s - 6, 12, 0.10)
    p.d_unemp = _ramp(T, s - 6, 12, 3.0)
    out["joint_downturn"] = p

    p = flat("employment_shock", index0, T)
    p.index = index0 + _ramp(T, s, 0, 0.02)
    p.d_unemp = _ramp(T, s, 6, 1.5) - _ramp(T, s + 18, 12, 1.5)
    p.job_loss_frac, p.job_loss_size = 0.10, 0.30
    p.job_loss_start, p.job_loss_months = s + 1, 12
    out["employment_shock"] = p

    p = flat("recovery", index0, T)
    p.index = index0 + _ramp(T, s, 0, 0.03) - _ramp(T, s + 13, 24, 0.03)
    p.hpi_ratio = 1 - _ramp(T, s - 6, 12, 0.15) + _ramp(T, s + 12, 36, 0.15)
    p.d_unemp = _ramp(T, s - 6, 12, 2.0) - _ramp(T, s + 12, 24, 2.0)
    p.income_mult = 1 - _ramp(T, s - 6, 12, 0.05) + _ramp(T, s + 12, 24, 0.05)
    out["recovery"] = p
    return out


def isolated_shocks(index0: float, T: int = 120, shock_month: int = 58) -> dict[str, MacroPath]:
    """Rate-only / income-only / house-price-only / combined, for attribution."""
    s = shock_month
    rate = flat("rate_only", index0, T)
    rate.index = index0 + _ramp(T, s, 0, 0.03)
    inc = flat("income_only", index0, T)
    inc.income_mult = 1 - _ramp(T, s - 6, 12, 0.10)
    inc.d_unemp = _ramp(T, s - 6, 12, 3.0)
    hp = flat("house_price_only", index0, T)
    hp.hpi_ratio = 1 - _ramp(T, s - 6, 18, 0.20)
    comb = flat("combined", index0, T)
    comb.index, comb.income_mult, comb.d_unemp, comb.hpi_ratio = (
        rate.index, inc.income_mult, inc.d_unemp, hp.hpi_ratio)
    return {p.name: p for p in [flat("baseline", index0, T), rate, inc, hp, comb]}


def from_fed(fed_q: pd.DataFrame, index0: float, T: int = 120, start_month: int = 52,
             after: str = "hold", name: str = "fed", rate_override: float | None = None) -> MacroPath:
    """Map a quarterly Fed scenario onto months.

    Deltas are taken relative to the scenario's first quarter and phased in from
    ``start_month``. After the scenario ends (13 quarters) values are held
    (``after='hold'``) or revert linearly over 24 months (``'revert'``).
    ``rate_override``: replace the Fed short-rate path by a +x shock (hybrid scenario).
    """
    q = fed_q.reset_index(drop=True)
    qm = np.arange(len(q)) * 3                      # quarter k -> month offset 3k
    m = np.arange(qm[-1] + 1)
    d_rate = np.interp(m, qm, (q["t3m"] - q["t3m"].iloc[0]).values / 100.0)
    hpi_r = np.interp(m, qm, (q["hpi"] / q["hpi"].iloc[0]).values)
    d_u = np.interp(m, qm, (q["unemp"] - q["unemp"].iloc[0]).values)

    def place(vals, neutral):
        out = np.full(T + 1, neutral, dtype=float)
        L = min(len(vals), T + 1 - start_month)
        out[start_month:start_month + L] = vals[:L]
        end = start_month + L
        if end <= T:
            last = vals[L - 1]
            if after == "hold":
                out[end:] = last
            else:
                k = np.arange(T + 1 - end)
                out[end:] = neutral + (last - neutral) * np.clip(1 - (k + 1) / 24, 0, 1)
        return out

    p = flat(name, index0, T)
    rate_dev = place(d_rate, 0.0)
    if rate_override is not None:
        rate_dev = _ramp(T, start_month + 6, 0, rate_override)
    p.index = np.maximum(index0 + rate_dev, 0.0)
    p.hpi_ratio = place(hpi_r, 1.0)
    p.d_unemp = place(d_u, 0.0)
    p.income_mult = 1 - np.maximum(p.d_unemp, 0) * 0.02   # ASSUMPTION: 2% income per pp unemp.
    p.meta = {"source": "Federal Reserve DFAST", "start_month": start_month, "after": after,
              "rate_override": rate_override}
    return p
