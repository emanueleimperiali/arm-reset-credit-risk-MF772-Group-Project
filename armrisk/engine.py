"""Mortgage cash-flow engine: coupon resets with caps, and monthly amortization.

Conventions
-----------
* Months are payment months t = 1..T. Arrays of shape (N, T) store month t in
  column t-1.
* The reference index is passed as an array over months 0..T (column 0 = value at
  origination), shape (T+1,) or (N, T+1). Decimals, not percent.
* Payments are recomputed every month from the current balance, current coupon
  and remaining term. For a constant coupon this reproduces the level annuity
  exactly, so the same code serves FRMs and ARMs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ContractTerms


def annuity_payment(balance, monthly_rate, n_remaining):
    """Level payment that amortizes ``balance`` over ``n_remaining`` months.

    Handles j = 0 (payment = B / n) and n <= 0 (payment = balance).
    Works elementwise on arrays.
    """
    b = np.asarray(balance, dtype=float)
    j = np.asarray(monthly_rate, dtype=float)
    n = np.asarray(n_remaining, dtype=float)
    n_safe = np.maximum(n, 1.0)
    small = np.abs(j) < 1e-12
    j_safe = np.where(small, 1.0, j)
    level = b * j_safe / (1.0 - (1.0 + j_safe) ** (-n_safe))
    pay = np.where(small, b / n_safe, level)
    return np.where(n <= 0, b, pay)


def reset_months(terms: ContractTerms, horizon: int) -> np.ndarray:
    """Payment months (1-based) at which a new ARM coupon takes effect."""
    if not terms.is_arm:
        return np.array([], dtype=int)
    first = terms.fixed_months + 1
    return np.arange(first, min(horizon, terms.term_months) + 1, terms.reset_every)


def _round_to(x, step):
    if not step:
        return x
    return np.round(x / step) * step


def coupon_path(terms: ContractTerms, c0, index, horizon: int) -> np.ndarray:
    """Annual coupon for each loan and payment month, shape (N, horizon).

    Parameters
    ----------
    c0 : array (N,) initial coupon.
    index : array (horizon+1,) or (N, horizon+1), reference index by month 0..horizon.
    """
    c0 = np.atleast_1d(np.asarray(c0, dtype=float))
    n = c0.shape[0]
    out = np.repeat(c0[:, None], horizon, axis=1)
    if not terms.is_arm:
        return out

    idx = np.asarray(index, dtype=float)
    if idx.ndim == 1:
        idx = np.broadcast_to(idx, (n, idx.shape[0]))
    if idx.shape[1] < horizon + 1:
        raise ValueError(f"index needs {horizon + 1} months (0..{horizon}), got {idx.shape[1]}")

    floor = terms.margin if terms.floor is None else terms.floor
    ceiling = c0 + terms.lifetime_cap
    prev = c0.copy()
    resets = reset_months(terms, horizon)
    for k, m in enumerate(resets):
        cap = terms.first_cap if k == 0 else terms.periodic_cap
        obs = max(m - terms.lookback_months, 0)
        target = _round_to(idx[:, obs] + terms.margin, terms.rounding)
        upper = np.minimum(ceiling, prev + cap)
        down = cap if terms.symmetric_caps else np.inf
        lower = np.maximum(floor, prev - down)
        new = np.minimum(upper, np.maximum(lower, target))
        out[:, m - 1:] = new[:, None]
        prev = new
    return out


@dataclass
class CashFlows:
    coupon: np.ndarray      # (N, T) annual rate in month t
    payment: np.ndarray     # (N, T) scheduled P&I payment
    interest: np.ndarray
    principal: np.ndarray
    bal_open: np.ndarray
    bal_close: np.ndarray

    @property
    def n_loans(self) -> int:
        return self.payment.shape[0]

    @property
    def horizon(self) -> int:
        return self.payment.shape[1]

    def reset_shock(self, month: int) -> np.ndarray:
        """Payment(after reset) / Payment(before) - 1 at payment month ``month``."""
        return self.payment[:, month - 1] / self.payment[:, month - 2] - 1.0


def amortize(balance0, coupons: np.ndarray, term_months: int) -> CashFlows:
    """Run the monthly amortization for given coupon paths (N, T)."""
    b = np.atleast_1d(np.asarray(balance0, dtype=float)).copy()
    n, horizon = coupons.shape
    shp = (n, horizon)
    pay, intr, prin, bo, bc = (np.zeros(shp) for _ in range(5))
    for t in range(horizon):
        remaining = term_months - t
        j = coupons[:, t] / 12.0
        p = annuity_payment(b, j, remaining)
        i = j * b
        pr = np.minimum(p - i, b)           # final payment clears the balance exactly
        if remaining <= 0:
            p, i, pr = np.zeros(n), np.zeros(n), np.zeros(n)
        bo[:, t] = b
        pay[:, t] = i + pr
        intr[:, t] = i
        prin[:, t] = pr
        b = b - pr
        b[np.abs(b) < 1e-6] = 0.0
        bc[:, t] = b
    return CashFlows(coupons, pay, intr, prin, bo, bc)


def run_contract(terms: ContractTerms, balance0, c0, index, horizon: int) -> CashFlows:
    """Coupon path + amortization for one contract type."""
    cpn = coupon_path(terms, c0, index, horizon)
    return amortize(balance0, cpn, terms.term_months)
